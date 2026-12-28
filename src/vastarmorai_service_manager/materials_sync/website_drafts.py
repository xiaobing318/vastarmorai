"""Keep only verified, parked website safety decisions from the stopped destination."""

from dataclasses import dataclass, field
import json
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.documents import _evidence_status
from vastarmorai_mcp_materials.fragment_scope import frame_key


_PARKED = {"_origin", "binding", "_layoutKey", "_round", "_gaps", "_holds"}
_BUSY = "官网理解任务或回执尚未完成，请先在原实例处理"
_UNMAPPED = "官网断点的限制无法对应到原件位置，请保留原库"


@dataclass
class Snapshot:
    parked: dict = field(default_factory=dict)
    trials: dict = field(default_factory=dict)
    active: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)
    backfill: int = -1


def read(queue) -> Snapshot:
    """Inspect progress under the queue lock. Do not open originals or start the worker."""
    tables = {name for name, in queue.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' AND (name LIKE 'official_%' OR name='backfill')")}
    snapshot = Snapshot()
    if "backfill" in tables:
        snapshot.backfill = queue.execute("SELECT COALESCE(MAX(epoch),-1) FROM backfill").fetchone()[0]
    if "official_attempts" in tables:
        fields = ("binding", "base", "id", "state", "attempts", "location")
        for row in queue.execute("SELECT binding,base,id,state,attempts,location FROM official_attempts"):
            snapshot.trials[row[0]] = dict(zip(fields, row))
    if "official_drafts" not in tables:
        return snapshot
    from . import reviews_cache

    for path, data in queue.execute("SELECT path,CAST(data AS BLOB) FROM official_drafts"):
        try:
            draft = json.loads(data)
            if not isinstance(draft, dict) or draft.pop("_checksum", None) != reviews_cache.key(draft):
                raise ValueError(_UNMAPPED)
        except (TypeError, ValueError, RecursionError):
            raise ValueError(_UNMAPPED) from None
        if not all(isinstance(draft.get(k), str) for k in ("_origin", "binding", "_layoutKey", "_round")):
            raise ValueError(_BUSY)
        if draft.keys() == _PARKED and isinstance(draft["_holds"], list) and isinstance(draft["_gaps"], dict):
            snapshot.parked[path] = data
        elif (draft.get("_layout") == 3 and isinstance(draft.get("fragments"), list)
              and isinstance(draft.get("executionProcessor"), str) and isinstance(draft.get("_stamp"), str)):
            snapshot.active[path] = (draft["_origin"], draft["_round"], draft["executionProcessor"])
        else:
            raise ValueError(_BUSY)
    if snapshot.active and "official_failures" in tables:
        snapshot.failures = dict(queue.execute("SELECT path,stamp FROM official_failures WHERE attempts>=3"))
    return snapshot


def busy(db, snapshot):
    """A published disposition outlives the round. Its retained counter alone is not work."""
    pending = {k: t for k, t in snapshot.trials.items() if t["base"] or t["state"] != "open"}
    if not (pending or snapshot.active):
        return False
    from . import official_wait, veto

    active = database.read_head(db).active
    rollback = veto._read(db, "lastRollback").get("epoch", 0)
    # Mirror official_understanding._enabled without starting a writable Intake.
    enabled = snapshot.backfill >= rollback or (not rollback and official_wait.has_website(db, active))
    for path, (origin, base, execution) in snapshot.active.items():
        row = db.execute(
            "SELECT raw,url,source FROM documents WHERE version=? AND path=? "
            "AND restriction='' AND section<>'Knowledge'", (active, path),
        ).fetchone()
        if not row:
            raise ValueError(_BUSY)
        raw, url, encoded = row
        source = json.loads(encoded)
        marker = official_wait.disposition(source, origin)
        authorized = official_wait.authorized(snapshot.trials.get(origin), marker, rollback)
        stamp = official_wait.failure_stamp(execution, origin, base, source)
        if (not (enabled or authorized) or snapshot.failures.get(path) == stamp
                or not official_copies.eligible(url, source)
                or official_wait.origin(path, raw, source, database.link_digests(db, active, path)) != origin):
            raise ValueError(_BUSY)
    if snapshot.active:
        return True
    # Terminal rounds stay in the queue after publication, including after rollback.
    for encoded, in db.execute(
        """SELECT json_extract(d.source,'$.summaryDisposition') FROM documents d
           JOIN versions v ON v.id=d.version WHERE v.confirmed=1 AND d.section<>'Knowledge'
           AND json_type(d.source,'$.summaryDisposition')='object'""",
    ):
        marker = json.loads(encoded)
        if (trial := pending.get(marker.get("binding"))) and all(
                marker.get(k) == v for k, v in official_wait.outcome(trial).items()):
            del pending[trial["binding"]]
    if not pending:
        return False
    for path, raw, url, encoded in db.execute(
        "SELECT path,raw,url,source FROM documents WHERE version=? AND restriction='' AND section<>'Knowledge'",
        (active,),
    ):
        source = json.loads(encoded)
        if not official_copies.eligible(url, source):
            continue
        origin = official_wait.origin(path, raw, source, database.link_digests(db, active, path))
        if trial := pending.get(origin):
            marker = official_wait.disposition(source, origin)
            if official_wait.authorized(trial, marker, rollback):
                return True
            if not trial["base"] and not marker:
                if not enabled:
                    raise ValueError(_BUSY)
                return True
    return False


def _bound(db, path, origin):
    from . import official_wait

    for version, raw, encoded, url in db.execute(
        """SELECT d.version,d.raw,d.source,d.url FROM documents d JOIN versions v ON d.version=v.id
           WHERE d.path=? AND v.confirmed=1 AND d.section<>'Knowledge' ORDER BY d.version DESC""", (path,),
    ):
        source = json.loads(encoded)
        links = database.link_digests(db, version, path)
        if official_copies.eligible(url, source) and official_wait.origin(path, raw, source, links) == origin:
            return version, raw, source, official_copies.available(source, links)
    raise ValueError(_UNMAPPED)


def _check_gaps(db, body, links, gaps):
    """A denied gap also names an absolute position after the article and earlier attachments."""
    pending = {gap["position"]: gap for gap in gaps.values() if gap.get("safety")}
    if not pending:
        return
    from .knowledge_files import SUPPORTED_SUFFIXES, iter_fragments
    from .veto_merge import _attachment_members

    offset = sum(1 for _ in iter_fragments("正文.md", body.encode(), outline=True)) if body else 0
    for url, digest in links.items():
        file = PurePosixPath(urlsplit(url).path)
        if file.suffix.lower() not in SUPPORTED_SUFFIXES | {".zip"}:
            continue
        for name, data in _attachment_members(db, file.name, digest):
            for view in iter_fragments(name, data, outline=True):
                if gap := pending.pop(offset, None):
                    if (gap["url"], gap["sha256"], gap["name"], gap["location"]) != (
                            url, digest, name, view["location"]):
                        raise ValueError(_UNMAPPED)
                    if not pending:
                        return
                offset += 1
    raise ValueError(_UNMAPPED)


def capture(db, snapshot, records):
    """Reapply the worker's own checksum and parking rules before accepting any position."""
    if busy(db, snapshot):
        raise ValueError(_BUSY)
    if not snapshot.parked:
        return {}
    from . import official_understanding as worker, veto
    from .veto_merge import check_official_frames

    origins = {}
    verified = set()
    for path, data in snapshot.parked.items():
        draft = worker._restore(data)
        if not draft:
            raise ValueError(_UNMAPPED)
        origin = draft["_origin"]
        if (worker._checkpoint(draft).encode() != data
                or worker._restore(worker._park(data, (origin, draft["binding"]))) != draft):
            raise ValueError(_UNMAPPED)
        # Retry counters alone are private progress, never a disclosure decision.
        if not draft["_holds"]:
            continue
        version, raw, source, links = _bound(db, path, origin)
        if (draft["_round"] != snapshot.trials.get(origin, {}).get("base", "")
                or official_copies.binding(path, raw, source, links) != draft["binding"]):
            raise ValueError(_UNMAPPED)
        meta, body = official_copies.page(raw)
        if _evidence_status(meta) != "verified":
            links, body = official_copies.reviewable(meta, source, links), ""
        if any(links.get(p.get("url")) != p.get("sha256") for p in draft["_holds"]):
            raise ValueError(_UNMAPPED)
        _check_gaps(db, "" if source.get("reviewBase") else body, links, draft["_gaps"])
        frames = {frame_key(p) for p in draft["_holds"]}
        check_official_frames(db, version, path, frames, verified=verified)
        for part in draft["_holds"]:
            veto.add_unsafe(records, part)
        origins[path] = origin
    return origins


def require(db, origins):
    for path, origin in origins.items():
        _bound(db, path, origin)
