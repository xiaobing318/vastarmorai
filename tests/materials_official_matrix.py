"""Score a frozen official cohort in one fresh materials_installed.deployment.

Use materials_only, live and hybrid, with scheduled updates disabled. The installed
worker may have started before deployment yielded. Only its private, run-specific
logs and the selected originals can substantiate this run. This checks processing,
publication, authorization and retrieval. It does not grade visual truth.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import time

import httpx

from tests import customer_stack, knowledge_live, materials_campaign_chat, materials_cohort, materials_evidence as traces
from tests import materials_installed as installed, materials_live, materials_poll, materials_replay, materials_stages as stages
from tests import materials_tool_contract as wire, materials_visuals, pixel_permissions
from tests.materials_versions import API
from tests.validation_report import Report
from vastarmorai_mcp_materials import (
    contract, database, evidence_projection as evidence, knowledge_vectors, official_copies, official_metrics,
    pixel_access, vector_store,
)
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.documents import _evidence_status, _in_category, _two_column_table_cells, parse_document
from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames
from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES
from vastarmorai_service_manager.materials_sync import (
    knowledge_understand, official_store, official_understanding as official, official_wait, preview_policy,
    preview_refs, preview_store,
    reasoning_policy, repository, reviews, reviews_cache,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.pipeline import readers
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.schema import encode
from vastarmorai_service_manager.materials_sync.summary_policy import MAX_ATTEMPTS


class MatrixIncomplete(RuntimeError):
    """No successful comparison is possible from this run."""


class CoverageGap(MatrixIncomplete):
    """All probes completed on one stable worker, but some evidence could not be verified."""


def _require(test, reason):
    if not test:
        raise MatrixIncomplete(reason)


@dataclass(frozen=True)
class _Budget:
    deadline: float
    stop: object

    def remaining(self):
        if self.stop is not None and (self.stop() if callable(self.stop) else self.stop.is_set()):
            raise MatrixIncomplete("cancelled")
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise MatrixIncomplete("timeout")
        return seconds

    def pause(self):
        time.sleep(min(1, self.remaining()))


@dataclass(repr=False)
class _Page:
    original: materials_cohort.Original
    raw: str
    source: dict
    links: dict
    copy: dict
    marker: dict

    def state(self, failures, summaries=0):
        if not self.original.eligible:
            return "control"
        if self.marker:
            return self.marker["state"]
        if failures >= MAX_ATTEMPTS:
            return "exhausted"
        if failures or summaries:
            return "transient"
        return self.copy["state"] if self.copy else "pending"


def _original(path, section, raw, source, restriction, page, links):
    """Invert only changes made by official interpretation and the published excerpt."""
    baseline = source.copy()
    for key in ("understanding", "summaryDisposition"):
        baseline.pop(key, None)
    if rows := baseline.pop("reviewedFacts", None):
        raw = reviews._base(parse_document(path, raw), baseline, rows).raw
    payload = [path, section, raw, baseline, restriction, page, links]
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _pages(db, head, selected):
    """Use the same identity as materials_cohort, including path and original attachment order."""
    result = {}
    with database.reader(db) as conn:
        if database.read_head(conn) != head:
            return None
        repository._check_version(conn, head.active)
        for path, section, raw, encoded, restricted in conn.execute(
                "SELECT path,section,raw,source,restriction FROM documents WHERE version=?", (head.active,)):
            item = selected.get(path)
            _require(item and item.section == section and item.restricted == bool(restricted), "cohort")
            source = json.loads(encoded)
            assets = list(conn.execute(
                "SELECT position,url,digest,json_extract(metadata,'$.mime') FROM links JOIN assets USING(version,url) "
                "WHERE version=? AND path=? ORDER BY position", (head.active, path)))
            page = conn.execute("SELECT digest FROM source_pages WHERE version=? AND path=?",
                                (head.active, path)).fetchone()
            _require(_original(path, section, raw, source, restricted, page, assets) == item.fingerprint
                     and len(assets) == item.links, "original")
            links = {url: digest for _, url, digest, _ in assets}
            copy = official_copies.current(path, raw, source, links, private=True)
            marker = official_wait.disposition(source, official_wait.origin(path, raw, source, links)) or {}
            _require(("understanding" not in source or copy) and ("summaryDisposition" not in source or marker),
                     "unbound-copy")
            _require(item.eligible or not (copy or marker or source.get("reviewedFacts")), "control-processed")
            result[path] = _Page(item, raw, source, links, copy, marker)
    _require(result.keys() == selected.keys(), "missing-sample")
    return result


def _profile(client, gateway, db, model, key, budget):
    # Bind the process-owned workspace before any administration request.
    stack = db.parents[3]
    _require(__debug__ and stack in installed._INITIALIZED and installed._workspace(stack) ==
             installed._INITIALIZED[stack][0], "workspace")
    _, runtime = materials_live._runtime(db, gateway)
    _require(re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", gateway) and not client.follow_redirects
             and str(client.base_url).rstrip("/") == runtime["endpoints"]["admin"]
             and client.base_url.host == "127.0.0.1", "loopback")
    config = json.loads((db.parents[2] / "config/vastarmorai.json").read_bytes())
    settings = installed.sync_settings(client)["settings"]
    _require(settings["enabled"] is False and settings["hybrid"] is True, "settings")
    while True:
        budget.remaining()
        status = client.get(API + "/status").raise_for_status().json()
        info = status["reasoning"]
        if info["ready"]:
            break
        budget.pause()
    _require(info["model"] == model and info["multimodal"] and re.fullmatch("[0-9a-f]{64}", info["identity"]),
             "model")
    logs = db.parents[2] / "state/logs"
    checked = knowledge_live._model(runtime, logs, {}, diagnostic=True, key=key, model=model,
                                    requested=info["savedByStage"])
    _require(checked["valid"] == info["levels"] and stages.effective(info["levels"], info["savedByStage"])
             == info["effectiveByStage"], "effort")
    root = Path(config["llamaServer"]["modelsRoot"])
    pin = asyncio.run(materials_replay.pin(db, gateway, model, root, key=key))
    _require(pin and pin.identity.run == runtime["runId"] and pin.inputs.get("visual")
             and pin.worker[1] == checked["workerPid"], "owner")
    return pin, info, logs / pin.identity.run


def _private(db, head, pages, info, pin):
    """Inspect failures without acknowledging a retry or creating a missing queue."""
    intake = Intake(repository.Repository(db))
    _require(intake.uid == head.uuid, "library")
    with preview_store.reader(intake) as conn:
        policy = preview_policy.read(conn)
        expected = reasoning_policy.execution(pin.inputs, info["effectiveByStage"]["public_review"],
                                              purpose="public_review")["visual"]
        _require(policy.generation and policy.managed == preview_store.fingerprint([info["identity"], expected]),
                 "review-policy")
        tables = {name for name, in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        started = ("backfill" in tables and bool(conn.execute("SELECT 1 FROM backfill").fetchone())
                   or "official_drafts" in tables and bool(conn.execute("SELECT 1 FROM official_drafts").fetchone()))
        failures = {}
        if "official_failures" in tables:
            execution = _execution(pin, info)
            for path, stamp, attempts in conn.execute("SELECT path,stamp,attempts FROM official_failures"):
                if path not in pages or pages[path].marker:
                    continue
                page = pages[path]
                origin = official_wait.origin(path, page.raw, page.source, page.links)
                expected = reviews_cache.key(execution, origin, "", page.source.get("reviewedFacts", []),
                                             page.source.get("conflicts", []))
                if stamp == expected:
                    failures[path] = attempts, 0
        # An open summary round can pass three when a different fragment
        # fails for the first time. Only the published marker closes it.
        if "official_attempts" in tables:
            trials = dict(conn.execute("SELECT binding,attempts FROM official_attempts WHERE base=''"))
            if trials:
                for path, page in pages.items():
                    if page.original.eligible and not (page.copy or page.marker):
                        origin = official_wait.origin(path, page.raw, page.source, page.links)
                        if origin in trials:
                            failures[path] = failures.get(path, (0, 0))[0], trials[origin]
    return failures, bool(started or failures), policy


def _execution(pin, info):
    execution = reasoning_policy.execution(pin.inputs, info["effectiveByStage"]["understand"], purpose="understand")
    return official._processor(execution)


def _events(logs, pin, info):
    """Exclude discarded calls. Do not echo model inputs or private supervisor lines."""
    sent, done, discarded = {}, {}, set()
    budgets = stages.outbound(info["levels"], info["savedByStage"])
    for log in logs.glob("supervisor.log*"):
        _require(not log.is_symlink() and log.is_file(), "logs")
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if event := traces._OUT.search(line):
                    name, purpose, level, stamp, wave, request, slot, field = event.groups()
                    key = wave, request, slot
                    meta = traces._metadata(line[event.end():], purpose, pin.identity.library)
                    _require(key not in sent and name == pin.target.name and level == budgets[stages.stage(purpose)]
                             and field == ("omitted" if level == "webui-max" else "present"), "dispatch")
                    if purpose != "ocr":
                        expected = reasoning_policy.execution(pin.inputs, level if field == "present" else "",
                                                              purpose=purpose)
                        _require(meta["execution"] in expected.values(), "execution")
                    sent[key] = int(stamp), (purpose, meta["position"], meta["input"], level, meta["execution"])
                elif event := traces._DONE.search(line):
                    stamp, purpose, *key = event.groups()
                    _require(tuple(key) not in done, "duplicate-completion")
                    done[tuple(key)] = int(stamp), purpose
                elif "materials-vision-policy" in line and "resultDiscarded=1" in line:
                    discarded.add(re.search(r"wave=(\d+) request=(\d+) slot=(\d+)", line).groups())
    return {event for key, (start, event) in sent.items() if key in done and key not in discarded
            and done[key][1] == event[0] and start <= done[key][0]}


def _positions(db, head, page, events, budget):
    """Reopen the actual body and attachments, including paired crops and omitted positions."""
    store = repository.Repository(db)
    path, copy = page.original.path, page.copy
    record = official_store.read(store, path, head.revision)
    _require(record["binding"] == copy["binding"], "binding")
    parts, gaps = copy["fragments"], copy.get("skipped", [])
    _require(all(official._valid_gap(row) for row in gaps), "gap")
    excluded = {row["position"]: row for row in gaps}
    _require(len(excluded) == len(gaps), "duplicate-gap")
    if gaps:
        _require(copy.get("skipOrigin") == official_wait.layout_key(record["origin"]), "layout")
    completed = {(purpose, position, level) for purpose, position, _, level, _ in events}
    errors, cursor, consumed = [], 0, 0
    for offset, source, first in official._parts(store, record, errors, {}):
        budget.remaining()
        group = [first]
        if detail := first.pop("detail", None):
            group.append(detail)
        _require(consumed == offset, "position")
        keeper = None
        for number, original in enumerate(group, offset):
            consumed += 1
            gap = excluded.get(number)
            if not gap:
                _require(cursor < len(parts), "missing-position")
                part = parts[cursor]
                cursor += 1
                if keeper is None:
                    _require(number == offset, "orphan-crop")
                    views = [readers.pixels(view) for view in group] if part.get("textOutcome") == "empty" else group
                    keeper = Position("official", copy["binding"], offset, encode(source)).fingerprint(views)
                _require(part.get("inputDigest") == keeper and part.get("position", number) == number
                         and part.get("text") == views[number - offset]["text"]
                         and part["visual"] == bool(original.get("image"))
                         and part.get("records", []) == original.get("records", []), "physical-input")
                if "literalCount" in part:
                    literal = knowledge_understand.extract(original)
                    limit = literal["literalCount"]
                    _require(limit == part["literalCount"] and literal["candidates"] == part["candidates"][:limit]
                             and literal["rows"] == part["rows"][:limit]
                             and literal.get("sheetName") == part.get("sheetName"), "physical-row")
                levels = part.get("actualByStage", {})
                _require("validity" in levels and levels.keys() & {"understand", "confirm"}, "stages")
                stamp = traces.position_digest(keeper)
                for purpose in levels.keys() & {"validity", "understand", "confirm"}:
                    _require((purpose, stamp, levels[purpose] or "webui-max") in completed, "position-trace")
            else:
                part = gap
                _require(gap["reason"] != "missing" or gap["attempts"] == MAX_ATTEMPTS, "early-stop")
            _require(source.items() <= part.items() and part["location"] == original["location"], "attachment")
    _require(cursor == len(parts) and consumed == len(parts) + len(gaps) and consumed, "coverage")
    return dict(positions=consumed, processed=cursor, skippedPositions=len(gaps), sourceErrors=len(errors),
                noInformation=sum(g["reason"] == "empty" for g in gaps),
                missingDetails=sum(g["reason"] == "detail" for g in gaps),
                unsupported=sum(g["reason"] == "unsupported" for g in gaps),
                exhaustedPositions=sum(g["reason"] == "missing" for g in gaps))


def _decisions(page, events, visible, listed):
    """An input match is insufficient. Check the corresponding decision and published occurrence."""
    path, copy = page.original.path, page.copy
    projected = page.source.copy()
    raw, public = official_copies.publication(path, page.raw, projected, page.links)
    rows = page.source.get("reviewedFacts", [])
    _require(raw == page.raw and rows == projected.get("reviewedFacts", []) and public == visible, "publication")
    issued = {row["id"]: row for row in rows if row["status"] == "approved"}
    _require(len(issued) == len(rows), "duplicate-review")
    seen, public_count, verified, decisions = set(), 0, 0, 0
    for n, part in enumerate(copy["fragments"]):
        view = public["fragments"][n] if public else {}
        accepted = {}
        _require(evidence.valid_inputs(part), "inputs")
        for kind in ("fact", "record", "observation"):
            all_proofs = evidence.decisions(part, copy["binding"], kind)
            decisions += len(all_proofs)
            for index, proof in evidence.approved(part, copy["binding"], kind).items():
                accepted[kind, index] = proof
                if not proof.get("manual"):
                    _require(proof["effort"] == part["actualByStage"]["verify"], "proof-effort")
                    traces._link(dict(proof, sourcePosition=part["inputDigest"],
                                      actualByStage=part["actualByStage"]), events)
                    verified += 1
        bound = set()
        for uid in view.get("reviewIds", ()):
            row = issued.get(uid)
            _require(row and uid not in seen and row["path"] == path and row["model"] == copy["processor"]
                     and row["url"] == part["url"] and row["sha256"] == part["sha256"], "review-owner")
            position = row["kind"], row["index"]
            proof = accepted.get(position)
            _require(proof and row.get("proof") == proof and position not in bound
                     and bool(row.get("automatic")) == ("manual" not in proof), "review-position")
            bound.add(position)
            seen.add(uid)
        for kind, field, refs in (("fact", "facts", "factRefs"), ("record", "records", "recordRefs")):
            for value, ref in zip(view.get(field, ()), view.get(refs, ()), strict=True):
                i = ref["index"]
                _require((kind, i) in bound and ref == evidence.reference(part, kind, i)
                         and value == evidence.values(part, kind)[i], "public-position")
                public_count += 1
        observations = view.get("observations", [])
        if observations:
            _require(observations == [evidence.values(part, k)[i] for k, i in sorted(bound) if k == "observation"],
                     "public-observation")
            public_count += len(observations)
    _require(seen == issued.keys() and decisions == sum(len(part.get("proofs", [])) for part in copy["fragments"]),
             "unbound-proof")
    catalog = {r["id"]: r for r in listed if r["path"] == path}
    _require({uid for uid, row in catalog.items() if row["status"] == "approved"} == seen, "review-list")
    automated = sum(bool(row.get("automatic")) for row in issued.values())
    return dict(proofs=decisions, supported=verified, automatic=automated, manual=len(issued) - automated,
                publicEvidence=public_count, pendingReview=sum(row["status"] == "pending" for row in catalog.values()),
                rejected=sum(row["status"] == "rejected" for row in catalog.values()))


def _permitted(db, head, policy, snapshot):
    """Verify current supervisor grants against the sealed, private per-frame decisions."""
    intake, view = _review_view(db, head, policy)
    expected, by_owner, reviews = set(), Counter(), set()
    with preview_store.reader(intake) as conn:
        _require(view.current(conn), "private-revision")
        for (owner, i), frame in view.frames.items():
            if (frame.key in view.blocked or (owner, i) in view.exclusions or not frame.allowed(conn)):
                continue
            item = snapshot.official[owner]
            part = item["fragments"][i]
            if part.get("visual") and frame_key(part) not in unavailable_frames(item):
                expected.add(pixel_access.source(owner, item, i))
                by_owner[owner] += 1
                cursor = preview_store._state(conn, frame.key)[0]
                reviews.update(traces.position_digest([owner, frame.index, tile]) for tile in range(cursor))
    permits = pixel_permissions.current(db, head.revision)
    _require(permits.frames == expected and (not expected or permits.revision == head.revision), "pixel-grants")
    return permits, by_owner, reviews


def _index(db, head, status, progress, policy):
    source = database.snapshot(db)
    if source.head != head:
        return None
    snapshot = build_snapshot(source)
    _require(not source.knowledge and not snapshot.errors, "catalog")
    embedding = materials_visuals._embedding(db, True)
    _require(embedding.vision and status["embeddingModel"] == embedding.model
             and status["embeddingDimensions"] == embedding.dimensions, "embedding")
    target = vector_store.manifest(head.revision, snapshot.documents, embedding)
    counts = status["indexProgress"]
    if not (counts["done"] == counts["total"] == len(target.prompts) > 0 and progress.get("revision") == head.revision):
        return None
    permits, granted, reviews = _permitted(db, head, policy, snapshot)
    plan = knowledge_vectors.plan(head.revision, {}, embedding, official=snapshot.official, permits=permits)
    # Website text belongs to the main catalog. The separate knowledge cache
    # can legitimately be empty when the cohort has no authorized pictures.
    if any(progress.get(k + "Done", 0) != n or progress.get(k + "Total", 0) != n
           for k, n in (("text", 0), ("image", 0), ("officialImage", len(plan.images)))):
        return None
    for cache, manifest in ((vector_store.cache_path(db), target), (knowledge_vectors.cache_path(db), plan.target)):
        if not manifest.documents and not cache.exists():
            continue
        before = vector_store.stamp(cache)
        if (vector_store.load(cache, manifest).keys() != manifest.documents.keys()
                or vector_store.stamp(cache) != before):
            return None
    _require(all(permits.key(head.revision, owner, snapshot.official[owner], i) for owner, i in plan.images.values()),
             "indexed-without-grant")
    indexed = Counter(owner for owner, _ in plan.images.values())
    return snapshot, permits, granted, indexed, len(target.prompts), reviews


def _archives(db, head, budget):
    with database.reader(db) as conn:
        _require(database.read_head(conn) == head, "switched")
        count = 0
        for digest, in conn.execute("SELECT digest FROM assets WHERE version=? UNION "
                                    "SELECT digest FROM source_pages WHERE version=?", (head.active, head.active)):
            budget.remaining()
            reviews_cache.original(conn, digest)
            count += 1
    return count


def _parameter(line):
    """Keep an exact field and value together, including the unit and qualifiers."""
    if table := _two_column_table_cells(line):
        return table
    if pair := re.fullmatch(r"(?:[-*+] )?([^：:|/\n]{1,36})[：:][ \t]*([^\n]{1,100})", line.strip()):
        return pair[1].strip(), pair[2].strip()
    return ()


def _probe(page, document):
    """Prefer an original parameter to a generated fact. Never supply the answer in the question."""
    facts = page.source.get("facts", {})
    owner = next(iter(facts.get("skus", ())), document.title)
    fields = [pair for line in document.body.splitlines() if (pair := _parameter(line))]
    labels = []
    for name in ("specifications", "overview"):
        for pair in facts.get(name, ()):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                labels.append((str(pair[0]).strip(), str(pair[1]).strip()))
    for label, value in (*labels, *fields):
        if (label and value and label not in ("参数", "字段", "项目", "型号", "产品编号")
                and re.search(r"\w", label) and value not in owner and "http" not in value
                and not value.startswith("//") and (label, value) in fields):
            return f"{owner[:96]} {label[:36]}", (label, value)
    return document.title[:128], ()


def _previews(reply, db, head, policy, permits):
    """Only a currently valid on-machine receipt can add a caption to returned website text."""
    envelope = (reply.meta or {}).get("vastarmorai/previews")
    if envelope is None:
        return {}, 0
    _require(set(envelope) == {"version", "items"} and envelope["version"] == 1
             and 1 <= len(envelope["items"]) <= 12, "preview-envelope")
    intake, state = _review_view(db, head, policy)
    returned = {row["relativePath"]: row["content"] for row in reply.structuredContent["results"] if row["content"]}
    seen, captions = set(), {}
    with preview_store.reader(intake) as conn:
        conn.row_factory = sqlite3.Row  # _entry reads the same named fields as the issuing queue.
        for item in envelope["items"]:
            ref = item["ref"]
            _require(item["source"] == "official" and re.fullmatch("[a-f0-9]{32}", ref)
                     and ref not in seen and ref not in reply.content[0].text, "preview-identity")
            seen.add(ref)
            instances = list(conn.execute("SELECT instance FROM preview_refs WHERE ref=?", (ref,)))
            _require(len(instances) == 1, "preview-instance")
            entry = preview_refs._entry(conn, state, instances[0][0], ref)
            owner = entry.candidate["owner"]
            heading = {key: entry.info[key] for key in ("kind", "source", "caption", "page") if key in entry.info}
            _require(owner in returned and item == dict(heading, ref=ref), "preview-source")
            if entry.frame:
                _require(permits.key(head.revision, owner, state.snapshot.official[owner], entry.frame.index),
                         "preview-grant")
            if entry.statement:
                line = OBSERVATION_PREFIX + entry.statement
                _require(line in returned[owner].splitlines(), "preview-statement")
                captions.setdefault(owner, set()).add(line)
    return captions, len(seen)


def _citation(reply, head, page, query, expected, snapshot, docs, *, db=None, policy=None, permits=None, section=None):
    data = reply.structuredContent
    _require(not reply.isError and len(reply.content) == 1 and wire._same(reply.content[0].text, data)
             and "vastarmorai://preview/" not in reply.content[0].text, "mcp-wire")
    answer = contract.SearchResponse.model_validate(data, strict=True)
    _require(answer.category == (section or page.original.section) and answer.category in TOOL_CATEGORIES.values()
             and answer.query == query
             and (answer.materialsVersion, answer.materialsEpoch) == (head.active, head.epoch), "mcp-revision")
    cited = matched = False
    allowed = {(r.relativePath, r.sourceUrl) for r in (answer.evidenceScopes or ())
               if r.returned and r.status == "verified"}
    captions, previews = _previews(reply, db, head, policy, permits)
    for row in answer.results:
        if not row.content:
            continue
        path = row.relativePath
        doc = docs.get(path)
        _require(doc and _in_category(doc, answer.category) and path not in snapshot.restricted_paths
                 and _evidence_status(doc.metadata) == "verified"
                 and answer.responseMode not in ("source_unverified", "metadata_only")
                 and (row.title, row.sourceUrl) == (doc.title, doc.source_url)
                 and row.verifiedAt == str(doc.metadata.get("verified_at", "unknown"))
                 and row.sourceStatus == doc.metadata.get("source_status")
                 and row.pageType == doc.metadata.get("page_type", "unknown"), "mcp-owner")
        source = [doc.body, doc.content_body or ""]
        source.extend(official_metrics.line(m) for m in snapshot.measurements.get(path, ()))
        lines = [line.strip(" …") for line in row.content.splitlines() if line.strip(" …")]
        _require(lines and all(line in captions.get(path, ()) or any(line in block for block in source)
                               for line in lines), "mcp-content")
        if path == page.original.path and (answer.responseMode != "partial_evidence"
                                           or (path, doc.source_url) in allowed):
            cited = True
            if expected and any(_parameter(line) == expected for line in lines):
                matched = True
    return dict(queried=1, cited=int(cited), previews=previews, parameterQueries=int(bool(expected)),
                matched=int(matched), truncated=int(answer.truncated),
                retrievalMiss=int(not cited or bool(expected and not matched)))


async def _queries(gateway, model, run, budget, head, pages, snapshot, db, policy, permits, *, key, levels):
    tools = {category: name for name, category in TOOL_CATEGORIES.items()}
    docs = {d.relative_path: d for d in snapshot.documents}
    totals = Counter()
    async with asyncio.timeout(budget.remaining()), customer_stack.connect(gateway, model) as chat:
        for path, page in pages.items():
            if not page.original.eligible:
                continue
            budget.remaining()
            query, expected = _probe(page, docs[path])
            reply = await chat.session.call_tool(tools[page.original.section], {"query": query, "limit": 5})
            result = _citation(reply, head, page, query, expected, snapshot, docs,
                               db=db, policy=policy, permits=permits)
            run.event("official-query", digests=dict(item=page.original.fingerprint,
                      query=sha256(query.encode()).hexdigest()), **result)
            totals.update(result)

            def verify(reply, actual_query, category):
                return _citation(reply, head, page, actual_query, expected, snapshot, docs, db=db,
                                 policy=policy, permits=permits, section=category)

            totals.update(await materials_campaign_chat.ask(
                chat, key=key, page=page, query=query, expected=expected, run=run, levels=levels, verify=verify))
    return totals


def _review_view(db, head, policy):
    intake = Intake(repository.Repository(db))
    intake.preview_generation = policy.generation
    view = preview_store.view(intake, head.revision, policy.model, read_only=True)
    _require(not view.unknown and view.rejected is not None and view.policy == policy, "private-review")
    return intake, view


def _preview_exhausted(db, head, policy):
    intake, view = _review_view(db, head, policy)
    with preview_store.reader(intake) as conn:
        _require(view.current(conn), "private-revision")
        return sum(preview_store._state(conn, key)[1:] == ("retry", MAX_ATTEMPTS)
                   for key in {frame.key for frame in view.frames.values()} - view.blocked)


def _progress(client, db, pin):
    head = database.head(db)
    _require(head.uuid == pin.identity.library, "library")
    if head.pending is not None:
        return None
    activity = client.get(API + "/status").raise_for_status().json()
    current = client.get(knowledge_live._BASE + "status").raise_for_status().json()
    if head.revision == current["revision"] == activity["revision"]:
        return head, activity, current


def _wait(client, db, selected, run, pin, info, budget):
    previous, asked, transient = {}, False, set()
    cached, quiet, pages = None, None, {}
    notice = 0
    while True:
        budget.remaining()
        observed = materials_poll.snapshot(_progress, client, db, pin)
        if not observed:
            budget.pause()
            continue
        head, activity, current = observed
        _require(not current["entries"] and activity["version"] == head.active, "scope")
        progress, preview = activity["visionProgress"], activity["publicPreview"]
        _require(not progress["unreleased"], "unreleased")
        _require(activity["hybridStatus"] not in ("unavailable", "disabled"), "hybrid-unavailable")
        actual = activity["reasoning"]
        if not actual["ready"]:
            budget.pause()
            continue
        _require(all(actual[k] == info[k] for k in ("model", "identity", "levels", "savedByStage", "effectiveByStage")),
                 "model-changed")
        if head != cached:
            pages = materials_poll.snapshot(_pages, db, head, selected)
            if pages is None:
                budget.pause()
                continue
            cached = head
        try:
            failures, started, policy = _private(db, head, pages, info, pin)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            budget.pause()
            continue
        states = {}
        for path, page in pages.items():
            attempts, summaries = failures.get(path, (0, 0))
            state = states[path] = page.state(attempts, summaries)
            if state == "transient":
                transient.add(path)
            if previous.get(path) != (state, attempts, summaries):
                previous[path] = state, attempts, summaries
                run.event("official-state", digests={"item": page.original.fingerprint},
                          attempts=attempts, summaryAttempts=page.marker.get("attempts", summaries), **{state: True})
        counts = Counter(states.values())
        idle = not (activity["running"] or progress.get("requests") or progress.get("streaming"))
        if time.monotonic() >= notice:
            notice = time.monotonic() + 60
            run.event("official-progress", version=head.active, epoch=head.epoch, ready=counts["ready"],
                      pending=counts["pending"], transient=counts["transient"], exhausted=counts["exhausted"],
                      active=len(progress.get("requests", ())), previewPending=preview["pending"],
                      previewRetry=preview["retry"], hybridReady=activity["hybridStatus"] == "ready")
        # Match official._enabled on a fresh cohort. A 409 never acknowledged the request.
        auto = any("htmlSha256" in p.source or p.copy or p.marker for p in pages.values())
        if not (asked or auto or started) and idle and counts["pending"]:
            result = client.post(API + "/understand", json={"revision": head.revision})
            if result.status_code != 409:
                _require(result.raise_for_status().json()["accepted"] is True, "backfill")
                asked = True
                run.event("official-request", accepted=True)
        settled = (idle and not counts["pending"] and not counts["transient"]
                   and activity["visionStatus"] == "ready" and activity["hybridStatus"] == "ready"
                   and not (preview["pending"] or preview["unavailable"] or preview.get("refreshing")))
        if not settled or quiet != head:
            quiet = head if settled else None
            budget.pause()
            continue
        if preview["retry"] and _preview_exhausted(db, head, policy) != preview["retry"]:
            budget.pause()
            continue
        try:
            index = _index(db, head, activity, current.get("knowledgeIndex") or {}, policy)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            index = None
        if not index or materials_poll.snapshot(database.head, db) != head:
            budget.pause()
            continue
        wait = client.get(knowledge_live._BASE + "official-wait", params={"revision": head.revision, "pageSize": 100})
        listing = client.get(API + "/reviews")
        if wait.status_code == 409 or listing.status_code == 409:
            budget.pause()
            continue
        wait, listing = wait.raise_for_status().json(), listing.raise_for_status().json()
        if listing["revision"] != head.revision:
            budget.pause()
            continue
        markers = {p: s == "skipped" for p, s in states.items() if s in ("skipped", "waiting")}
        _require(wait["count"] == counts["waiting"] and wait["total"] == len(markers) == len(wait["items"])
                 and {r["path"]: r["skipped"] for r in wait["items"]} == markers, "waiting-list")
        counts.update(transientSamples=len(transient), previewExhausted=preview["retry"],
                      previewDenied=preview["denied"], previewAllowed=preview["allowed"])
        return head, pages, policy, index, listing["items"], counts


def exercise(client, gateway: str, db: Path, model: str, key: str, *, run: Report,
             selected: list[materials_cohort.Original], timeout=7200, stop=None) -> dict:
    """Check one installed, isolated comparison arm inside Report.recording().

    Return numeric counts only. Interrupted, incomplete and unprovable runs always
    fail the report. A retrieval miss or a model's terminal deferral is recorded
    separately from an integrity error. Never retry or approve on the user's behalf.
    """
    metrics = {}
    step = "selection"
    try:
        _require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout")
        budget = _Budget(time.monotonic() + timeout, stop)
        budget.remaining()
        cohort = {item.path: item for item in selected}
        eligible = sum(item.eligible for item in selected)
        _require(eligible and len(cohort) == len(selected) == len({item.fingerprint for item in selected}),
                 "selection")
        metrics.update(selected=len(cohort), eligible=eligible, controls=len(cohort) - eligible)
        run.event("official-start", **metrics)
        db = Path(db)
        step = "profile"
        pin, info, logs = _profile(client, gateway, db, model, key, budget)
        step = "processing"
        head, pages, policy, index, listed, counts = _wait(client, db, cohort, run, pin, info, budget)
        snapshot, permits, granted, indexed, text_vectors, reviews = index
        metrics.update(version=head.active, epoch=head.epoch, textVectors=text_vectors, hybrid=True,
                       **{field: counts[field] for field in ("ready", "partial", "missing", "exhausted", "waiting",
                           "skipped", "transientSamples", "previewExhausted", "previewDenied", "previewAllowed")})
        step = "archive"
        metrics.update(archived=_archives(db, head, budget))
        step = "traces"
        events = _events(logs, pin, info)
        _require(reviews <= {position for purpose, position, *_ in events if purpose == "public_review"},
                 "approval-trace")
        metrics.update(reviewedTiles=len(reviews))
        execution = _execution(pin, info)
        totals, processors = Counter(), set()
        for path, page in pages.items():
            budget.remaining()
            if not page.original.eligible:
                continue
            step = "positions"
            copy = page.copy
            detail = dict(granted=granted[path], indexed=indexed[path])
            digests = {"item": page.original.fingerprint}
            if copy:
                _require(copy["executionProcessor"] == execution and copy["processor"] != execution and
                         copy["reasoningEffort"] == info["effectiveByStage"]["understand"], "copy-execution")
                processors.add(copy["processor"])
                _require(len(processors) == 1, "mixed-processors")
                digests.update(binding=copy["binding"], processor=copy["processor"], execution=execution)
                detail.update(_positions(db, head, page, events, budget))
                step = "decisions"
                detail.update(_decisions(page, events, snapshot.official.get(path, {}), listed))
                detail.update(automaticSamples=int(detail["automatic"] > 0), manualSamples=int(detail["manual"] > 0))
            else:
                _require(path not in snapshot.official and not granted[path] and not indexed[path], "unearned")
            run.event("official-evidence", digests=digests, **detail)
            totals.update(detail)
        metrics.update({k: totals[k] for k in (
            "positions", "processed", "skippedPositions", "sourceErrors", "noInformation", "missingDetails",
            "unsupported", "exhaustedPositions", "proofs", "supported", "automatic", "manual", "automaticSamples",
            "manualSamples", "publicEvidence", "pendingReview", "rejected", "granted", "indexed",
        )})
        step = "queries"
        metrics.update(asyncio.run(_queries(gateway, model, run, budget, head, pages, snapshot, db, policy, permits,
                                            key=key, levels=info["levels"])))
        step = "stability"
        final = client.get(API + "/status").raise_for_status().json()
        _require(final["revision"] == head.revision and final["hybridStatus"] == "ready"
                 and final["reasoning"]["ready"] and all(info[k] == final["reasoning"][k] for k in
                       ("model", "identity", "levels", "savedByStage", "effectiveByStage"))
                 and database.head(db) == head and _private(db, head, pages, info, pin)[2] == policy
                 and pixel_permissions.current(db, head.revision) == permits
                 and asyncio.run(materials_replay._worker(pin.target, pin.check())) == pin.worker, "switched")
        budget.remaining()
        gaps = ("unsupported", "missingDetails", "exhaustedPositions", "sourceErrors", "previewExhausted")
        metrics["modelCoverage"] = metrics["ready"] == eligible and not any(metrics[k] for k in gaps)
        metrics["retrievalCoverage"] = metrics["queried"] == eligible and not metrics["retrievalMiss"]
        # An answer with no labelled value can finish the exercise. It cannot establish factual accuracy.
        metrics["chatFlowComplete"] = (metrics.get("chatQuestions") == metrics.get("chatCompleted") == eligible
                                       and not metrics.get("chatFailures") and not metrics.get("chatTimeouts"))
        metrics["complete"] = metrics["modelCoverage"] and metrics["retrievalCoverage"] and metrics["chatFlowComplete"]
        run.event("official-summary", **metrics)
        _require(metrics["complete"], "coverage")
        return metrics
    except Exception as exc:
        reason = (str(exc) if isinstance(exc, MatrixIncomplete) else
                  "timeout" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else step)
        run.event("official-incomplete", **{"failure-" + reason: True}, **metrics,
                  **materials_poll.diagnostic(exc, __name__))
        error = CoverageGap if reason == "coverage" and step == "stability" else MatrixIncomplete
        raise error(reason) from None
