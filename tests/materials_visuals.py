"""Inspect the synthetic acceptance profile without emitting claims, private labels or references."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

from tests import pixel_permissions, preview_samples
from tests.knowledge_live import _records
from tests.materials_live import show
from vastarmorai_mcp_materials import database, evidence_projection, knowledge_vectors, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import knowledge_verify, preview_policy, preview_store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake, _queue
from vastarmorai_service_manager.materials_sync.repository import Repository

_PUBLIC = "baseline.png"
_PRIVATE = "staff.png"
_SAMPLES = {"note.txt", "meter.xlsx", "manual.pdf", "chart.png", _PUBLIC, _PRIVATE}


def _held(item):
    parts = item["fragments"]
    return bool(parts) and all(p.get("safety") in ("blocked", "unknown") for p in parts)


def record_positions(part: dict, originals: list[dict]) -> list[int]:
    """Check zero-based original positions even if multiple rows have identical values."""
    rows, refs = part.get("records", ()), part.get("recordRefs", ())
    assert len(rows) == len(refs)
    positions = []
    for row, ref in zip(rows, refs, strict=True):
        index = ref["index"]
        assert type(index) is int and 0 <= index < len(originals) and (not positions or positions[-1] < index)
        encoded = json.dumps(originals[index], ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        assert originals[index] == row and ref["digest"] == sha256(encoded.encode()).hexdigest()
        positions.append(index)
    if len(rows) < len(originals):
        assert part.get("frameBlocked"), "部分记录未获准但原图仍可用"
    return positions


def reviewed_records(item: dict) -> int:
    """Compare the sealed per-position approvals to the filtered service view."""
    projected = database.serving_pair(item)
    count = 0
    for raw, view in zip(item["fragments"], projected["fragments"], strict=True):
        positions = record_positions(view, raw.get("records", []))
        approved = evidence_projection.approved(raw, item.get("skipLayout"), "record")
        assert positions == sorted(approved), "可检索记录与获准原始位置不符"
        count += len(positions)
    return count


def verify_copy(item, expected, digest, data, files, effort):
    """Bind each persisted interpretation to the input bytes before checking its serviceability."""
    name, parts = item["name"], item["fragments"]
    assert name in files, "当前版本存在预期外的录入文件"
    label = name if name in _SAMPLES else "fixture"
    private = name == _PRIVATE and _held(item)
    original = _records(files[name]) if name in (_PUBLIC, _PRIVATE) else None
    rows = [row for part in parts for row in part.get("records", ())]
    safety = [p["safety"] if p.get("safety") in ("allowed", "blocked", "unknown") else "invalid" for p in parts]
    predicates = {
        "ready": item["state"] == "ready",
        "digest": expected.pop(item["id"], None) == item["digest"] == digest == sha256(data).hexdigest(),
        "original": data == files[name], "effort": item["reasoningEffort"] == effort,
        "model": bool(item["model"]), "execution": bool(item["processor"] and item["executionProcessor"])
        and item["processor"] != item["executionProcessor"],
        "positions": bool(parts) and not item.get("skipped"),
        "summaries": bool(parts) and all(f["summary"].strip() for f in parts),
        "overview": bool(item["overview"].strip()) != private,
        "safety": name not in _SAMPLES or private or all(v == "allowed" for v in safety),
        "records": original is None or len(original) == 2 and rows == original,
    }
    projected = reviewed_records(item) if predicates["records"] and rows else 0
    show({"copy": label, "checks": predicates, "held": private, "safety": safety, "expectedEffort": effort,
          "rawRecords": len(original) if original is not None else None, "storedRecords": len(rows),
          "approvedRecords": projected,
          "reviewedByStage": sum("verify" in p.get("actualByStage", {}) for p in parts),
          "decisions": {status: sum(v.get("decision") == status for p in parts for v in p.get("proofs", ()))
                        for status in ("supported", "uncertain", "conflict")},
          "facts": sum(len(p.get("facts", ())) for p in parts),
          "approved": sum(len(p.get("approved", ())) for p in parts)})
    failed = [key for key, ok in predicates.items() if not ok]
    assert not failed, f"{label} 录入校验未通过 {failed}"


def held_cases(snapshot, names):
    """Determine the contract from the sealed safety decision, never from a missing API result."""
    held = set()
    for name in names:
        item, = [e for e in snapshot.knowledge.values() if e["name"] == name]
        if _held(item):
            held.add(name)
        else:
            assert all(p.get("safety") == "allowed" for p in item["fragments"]), "图表安全结论不一致"
    return held


def review_state(db: Path, revision: str, samples: set[str]) -> dict:
    """Explain discarded or ineligible synthetic frames without exposing their contents or owners."""
    queue = Intake(Repository(db))
    with preview_store.reader(queue) as conn:
        policy = preview_policy.read(conn)
    queue.preview_generation = policy.generation
    view = preview_store.view(queue, revision, policy.model, read_only=True)
    raw = {}
    with database.reader(db) as conn:
        head = database.read_head(conn)
        assert head.revision == revision
        for source, in conn.execute("SELECT source FROM documents WHERE version=? AND section='Knowledge'",
                                    (head.active,)):
            item = json.loads(source)["knowledge"]
            if item["name"] in samples:
                raw[item["name"]] = item
    result = {}
    with preview_store.reader(queue) as conn:
        current_policy = view.current(conn) and not view.unknown and view.rejected is not None
        for name in sorted(samples):
            entry = raw.get(name)
            details = result[name] = []
            if entry is None:
                continue
            owner = entry["id"]
            projected = view.snapshot.knowledge.get(owner, {}).get("fragments", [])
            for i, part in enumerate(entry["fragments"]):
                visible = projected[i] if i < len(projected) else {}
                frame = view.frames.get((owner, i))
                _, verdict, retries = preview_store._state(conn, frame.key) if frame else (0, "absent", 0)
                blocked = not current_policy or not frame or frame.key in view.blocked or (owner, i) in view.exclusions
                veto = bool(frame and frame.rejected(conn))
                proofs = part.get("proofs", [])
                details.append(dict(index=i, visual=bool(part.get("visual")), allowed=part.get("safety") == "allowed",
                                    facts=len(visible.get("facts", [])), candidates=len(part.get("candidates", [])),
                                    records=len(visible.get("records", [])), originals=len(part.get("records", [])),
                                    decisions={d: sum(p.get("decision") == d for p in proofs)
                                               for d in ("supported", "conflict", "uncertain")},
                                    policyCurrent=current_policy, frameBlocked=bool(visible.get("frameBlocked")),
                                    excluded=blocked, veto=veto,
                                    decision=verdict, attempts=retries,
                                    public=not blocked and not veto and verdict == "allowed"))
    return result


def _embedding(db, hybrid):
    if not hybrid:
        # A manifest-only check never opens a key file or sends a model request.
        return EmbeddingSettings(1, "0" * 64, 1, 1.0, "local",
                                 str(db.parent / "materials-embedding-0000000000000000.key"), dimensions=3, vision=True)
    home = db.parents[2]
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    run = state.read_state(directory)["runId"]
    return EmbeddingSettings(**state.read_json(directory / run / "materials-embedding.json"))


def plan_for(db: Path, source, snapshot, embedding):
    revision = source.head.revision
    permits = pixel_permissions.current(db, revision)
    return knowledge_vectors.plan(revision, source.knowledge, embedding, official=snapshot.official, permits=permits)


def index_ready(db: Path, head, progress) -> bool:
    """A new set of approved pixels can change the manifest without moving the publication."""
    if progress.get("revision") != head.revision:
        return False
    source = database.snapshot(db)
    if source.head != head:
        return False
    snapshot = build_snapshot(source)
    plan = plan_for(db, source, snapshot, _embedding(db, True))
    official = sum(owner in snapshot.official for owner, _ in plan.images.values())
    counts = {"text": len(plan.target.prompts) - len(plan.images),
              "image": len(plan.images) - official, "officialImage": official}
    if not counts["text"] or not all(progress.get(k + "Done", 0) == progress.get(k + "Total", 0) == n
                                     for k, n in counts.items()):
        return False
    try:
        current = vector_store.load(knowledge_vectors.cache_path(db), plan.target)
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise
        return False
    return current.keys() == plan.target.documents.keys() and database.head(db) == head


def _assert_private(db, head, item):
    assert not item.get("overview")
    permits = pixel_permissions.current(db, head.revision)
    for index, part in enumerate(item["fragments"]):
        assert not any(part.get(field) for field in ("text", "summary", "facts", "records", "observations"))
        try:
            request = dict(revision=head.revision, id=item["id"], index=index, stamp=item["stamp"],
                           query="实测", records=[], deadline=time.monotonic() + 30)
            knowledge_verify._prepare(Repository(db), request, permits=permits)
        except ValueError as exc:
            assert "未采纳" in str(exc), "核读未按安全结论隔离"
        else:
            raise AssertionError("受限图表进入原件核读")


def _check_record_request(db, head, item, public):
    part, = item["fragments"]
    query = preview_samples.EXACT if public else preview_samples.EXACT.replace("R8301", "R8302")
    payload = dict(revision=head.revision, id=item["id"], index=0, stamp=item["stamp"], query=query,
                   deadline=time.monotonic() + 30, records=part["recordRefs"])
    permits = pixel_permissions.current(db, head.revision)
    prompt, pixels, count = knowledge_verify._prepare(Repository(db), payload, permits=permits)
    assert count == 2 and all(value in prompt for value in preview_samples.VALUES)
    assert bool(pixels) == public, "即时核读未遵循当前画面授权"
    return bool(pixels)


def review_pair(db: Path, head, files, *, hybrid, repeated=False) -> bool:
    """Check the two owners separately. Counts alone cannot identify an independent visual veto."""
    source = database.snapshot(db)
    assert source.head == head
    snapshot = build_snapshot(source)
    held = _PRIVATE in held_cases(source, [_PRIVATE])
    plan = plan_for(db, source, snapshot, _embedding(db, hybrid))
    paths = vector_store.load(knowledge_vectors.cache_path(db), plan.target) if hybrid else plan.target.documents
    with closing(sqlite3.connect(_queue(db, head.uuid).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        policy = preview_policy.read(conn)
        assert policy.generation and policy.enabled(policy.model)
        frames = preview_store._frames(SimpleNamespace(uid=head.uuid), snapshot, policy.model,
                                       generation=policy.generation, models=policy.models(policy.model))
        for name in (_PUBLIC, _PRIVATE):
            item, = [e for e in source.knowledge.values() if e["name"] == name]
            owner = item["id"]
            restricted = name == _PRIVATE and held
            part, = item["fragments"]
            positions = record_positions(part, _records(files[name]))
            frame = frames[owner, 0]
            _, verdict, _ = preview_store._state(conn, frame.key)
            veto = frame.rejected(conn)
            inputs = [key for path in paths if path.startswith(owner + "/") for key in plan.target.documents[path]]
            text = sum(bool(plan.target.prompts[key]) for key in inputs)
            images = sum(key in plan.images for key in inputs)
            show({"projection": name, "held": restricted, "originalIndices": positions, "textInputs": text,
                  "imageInputs": images, "cacheVerified": hybrid, "independentReview": verdict, "persistentVeto": veto})
            if restricted:
                _assert_private(db, head, item)
                assert not inputs and not positions
            elif part.get("frameBlocked"):
                assert not images and verdict != "allowed"
                assert not positions or text
                raise AssertionError(f"{name} 未获得完整审核依据，无法实测独立预览决定")
            else:
                assert positions and text
                show({"projection": name, "immediateReadPixels": _check_record_request(
                    db, head, item, name == _PUBLIC)})
            if name == _PUBLIC:
                assert verdict == "allowed" and not veto and images, "公开图表缺少当代审图许可或向量"
            else:
                assert not images, "未获准公开的画面进入了向量输入"
                if not restricted:
                    assert veto and (repeated or verdict == "denied"), "可答私图缺少独立审图拒绝及持久否决"
    assert database.head(db) == head
    return held
