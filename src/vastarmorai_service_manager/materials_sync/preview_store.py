"""Private public-review decisions. No image bytes or prompts enter this database."""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from json.encoder import encode_basestring
import re
import sqlite3
from sys import getsizeof
from threading import Lock
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from vastarmorai_mcp_materials import database, database_index, knowledge_previews
from vastarmorai_mcp_materials.fragment_scope import blocked_frames, safety_blocks
from vastarmorai_mcp_runtime.paths import ordinary_path

from . import knowledge_store, preview_continuity, preview_policy, preview_raster, reviews_cache as cache
from .catalog import StaleRevision


@contextmanager
def connection(intake, *, veto=False, update=False):
    # Intake verifies the owner row, mode and underlying file identity first.
    with (intake._db(timeout=0.15) if veto else intake._db()) as db:
        with preview_continuity.transaction(db, intake.path, update=update or veto) as initialize:
            if initialize:
                _initialize(db)
            yield db


@contextmanager
def reader(intake):
    """Never create or migrate a private queue when checking a pixel grant."""
    from .knowledge_intake import _queue

    path = _queue(intake.repository.path, intake.uid)
    with history(path, intake.uid) as db:
        if path != intake.path or db is None:
            raise preview_continuity.Unavailable()
        yield db


@contextmanager
def history(path, uid):
    """Inspect a verified queue without initializing any private preview state."""
    from .knowledge_intake import _owner

    identity = _owner(path, uid)
    with closing(sqlite3.connect(ordinary_path(path).as_uri() + "?mode=ro", uri=True, timeout=.05)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT * FROM owner").fetchall() != [identity]:
            raise preview_continuity.Unavailable()
        yield db if preview_continuity.verify(db, path) else None
        if identity != _owner(path, uid):
            raise preview_continuity.Unavailable()


def _initialize(db):
    db.execute("CREATE TABLE preview_reviews("
               "key TEXT PRIMARY KEY, cursor INTEGER, status TEXT, failures INTEGER, stamp TEXT) STRICT")
    db.execute("CREATE TABLE preview_refs("
               "instance TEXT, ref TEXT, identity TEXT, candidate TEXT, touched INTEGER,"
               "PRIMARY KEY(instance,ref), UNIQUE(instance,identity)) STRICT")
    db.execute("CREATE INDEX preview_age ON preview_refs(instance,touched)")
    db.execute("CREATE TABLE preview_rejections("
               "key TEXT PRIMARY KEY, digest TEXT) STRICT, WITHOUT ROWID")
    db.execute("CREATE TABLE preview_rejection_sync("
               "id INTEGER PRIMARY KEY CHECK(id=1), ready INTEGER NOT NULL CHECK(ready IN (0,1))) STRICT")
    db.execute("CREATE TABLE preview_revocations(key TEXT PRIMARY KEY) STRICT")
    db.execute("CREATE TABLE preview_disabled(digest TEXT PRIMARY KEY) STRICT")


def invalidate_reasoning(intake):
    """Suspend visual approvals before writing a changed reasoning setting."""
    with connection(intake, update=True) as db:
        preview_policy.change(db)


def bind_reasoning(intake, model, level, levels=(), *, managed, execution=""):
    """Restore the same generation after a restart only for the same execution policy."""
    with connection(intake, update=True) as db:
        identity = fingerprint([managed, execution]) if managed and execution else managed
        return preview_policy.change(db, model, level, levels, managed=identity)


def _disabled(intake, revision) -> frozenset[str]:
    from . import veto

    with database.reader(intake.repository.path) as db:
        if database.read_head(db).revision != revision:
            raise StaleRevision("资料版本已变化")
        banned, _ = veto.previews(db)
    with connection(intake) as db:
        return frozenset(banned) | frozenset(row[0] for row in db.execute("SELECT digest FROM preview_disabled"))


def _official_sources(intake, revision):
    source = database.snapshot(intake.repository.path)
    if source.head.uuid != intake.uid or source.head.revision != revision or source.head.pending is not None:
        raise StaleRevision("资料版本已变化")
    snapshot = database_index.build_snapshot(source)
    sources = {}
    for frame in _frames(intake, snapshot, "").values():
        if not frame.official:
            continue
        digest, = frame.assets
        if digest not in sources:
            part = snapshot.official[frame.owner]["fragments"][frame.index]
            sources[digest] = dict(key=fingerprint([intake.uid, revision, frame.owner, digest]),
                                   owner=frame.owner, name=part["name"], location=frame.label)
    return sources


def official_images(intake, revision: str) -> list[dict]:
    """One admin-only example per original, including originals with no textual claims."""
    sources = _official_sources(intake, revision)
    disabled = _disabled(intake, revision)
    return [dict(row, blocked=digest in disabled) for digest, row in sources.items()]


def disable_official(intake, revision: str, key: str) -> None:
    """A veto follows identical bytes across aliases, publication changes and model revisions."""
    from . import veto

    sources = _official_sources(intake, revision)
    digest = next((d for d, row in sources.items() if row["key"] == key), None)
    with intake.preview_lock:
        if not digest or intake.repository.head().revision != revision:
            raise StaleRevision("资料版本已变化")
        # Advance the revision and persist the transferable denial before the
        # private queue. A crash at either side of its commit must stay blocked.
        veto.disable_image(intake.repository, revision, digest)
        intake.preview_view = None
        with connection(intake, update=True) as db:
            db.execute("INSERT OR IGNORE INTO preview_disabled VALUES(?)", (digest,))


_veto_guard = Lock()
_veto_gates = WeakValueDictionary()
_VETO_BUSY = "资料导入队列繁忙，未保存拒绝或撤销记录，请稍后重试"


@contextmanager
def _veto_writer(intake):
    # Independent Intakes can spend the entire SQLite busy budget behind
    # successive local proof fsyncs. Only serialize veto writers for this file.
    with _veto_guard:
        gate = _veto_gates.setdefault(intake.path, Lock())
    if not gate.acquire(timeout=1.0):
        raise ValueError(_VETO_BUSY)
    try:
        # Each writer verifies the last committed proof in its own transaction.
        with connection(intake, veto=True) as db:
            yield db
    except sqlite3.OperationalError as exc:
        if (getattr(exc, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise ValueError(_VETO_BUSY) from None
        raise
    finally:
        gate.release()


def remember_rejections(intake, selected):
    """Commit before the cache write. Missing keys then act as an interrupted-write marker."""
    with _veto_writer(intake) as db:
        db.executemany("INSERT OR REPLACE INTO preview_rejections VALUES(?,?)",
                       ((key, row["sha256"]) for row in selected for key in {row["id"], *cache.veto_claims(row)}))


def _seen(claim, owner):
    # Same canonical JSON as fingerprint(["withdrawn", claim, owner]).
    # Both values are strings, so quote them without rebuilding an encoder.
    pair = f'["withdrawn",{encode_basestring(claim)},{encode_basestring(owner)}]'
    return sha256(pair.encode()).hexdigest()


def _withdrawals(content):
    revoked = json.loads(content)
    if (not isinstance(revoked, dict)
            or any(not isinstance(owner, str) or not owner for owner in revoked.values())):
        raise preview_continuity.Unavailable()
    return frozenset(revoked), frozenset(_seen(key, owner) for key, owner in revoked.items())


# Reuse immutable projections of the complete input, never an authorization.
# Per-claim eviction during a long ordered scan would invalidate every hit.
_recent_withdrawals = lru_cache(maxsize=2)(_withdrawals)


_KEY_BATCH = 4096


@lru_cache(maxsize=64)
def _decode_keys(block: str) -> tuple[str, ...]:
    return tuple(json.loads(block))


def _holds(db):
    # Always read every key after proof verification. Reuse decoding only
    # for byte-identical batches, including across a same-size replacement.
    query = ("SELECT json_group_array(key) FROM (SELECT key FROM preview_revocations "
             "{} ORDER BY key LIMIT ?)")
    keys = []
    statement, params = query.format(""), (_KEY_BATCH,)
    while True:
        batch = _decode_keys(db.execute(statement, params).fetchone()[0])
        keys.extend(batch)
        if len(batch) < _KEY_BATCH:
            return frozenset(keys)
        statement, params = query.format("WHERE key>?"), (batch[-1], _KEY_BATCH)


def _revocation_keys(selected):
    keys = set()
    for row in selected:
        scope = preview_raster.location(row.get("originalLocation", row["locator"]))
        if urlsplit(row["url"]).path.lower().endswith(".zip"):
            scope = row["member"] + scope if scope and row.get("member") else ""
        keys.update(knowledge_store.preview_keys(row["sha256"], scope))
        # Only this exact proof is covered by the physical keys committed in
        # this transaction. A different legacy revocation still vetoes the file.
        keys.add(fingerprint(["revocation", row["id"], row["sha256"]]))
        keys.update(_seen(claim, row["owner"]) for claim in cache.veto_claims(row))
    return keys


def remember_revocations(intake, selected):
    """Keep the physical veto and all equivalent claim keys in the same private transaction."""
    keys = _revocation_keys(selected)
    with _veto_writer(intake) as db:
        db.executemany("INSERT OR IGNORE INTO preview_revocations VALUES(?)", ((key,) for key in keys))


@lru_cache(maxsize=4)
def _recover(path, revision, missing):
    """Scan only for unseen pre-preview withdrawals. Retry an unresolved set on a new revision."""
    with database.reader(path) as db:
        head = database.read_head(db)
        if head.revision != revision or head.pending is not None:
            raise StaleRevision("资料版本已变化")
        rows = cache.revocation_origins(db, dict(missing))
    return frozenset(_revocation_keys(rows))


def _rejections(intake, revision, *, read_only=False):
    from . import veto

    repo = intake.repository
    current, digests, origins, withdrawals = set(), set(), {}, {}
    legacy = False
    with cache.reading(repo.path) as (db, head):
        if head.revision != revision or head.uuid != intake.uid or head.pending is not None:
            raise StaleRevision("资料版本已变化")
        try:
            row = db.execute("SELECT content FROM maintenance WHERE name='revokedReviews'").fetchone()
            content = row[0] if row else "{}"
            project = _recent_withdrawals if getsizeof(content) <= 8 << 20 else _withdrawals
            revoked, expected = project(content)
            banned, portable = veto.previews(db)
            digests.update(banned)
        except (TypeError, ValueError, RecursionError):
            raise preview_continuity.Unavailable() from None
        try:
            slot = cache.local(db, head)
            legacy = slot.stamp is not None and "generated" not in slot.data
            trusted = not slot.data.get("error")
            current.update(slot.data["rejected"])
            if current and slot.dirty:
                saved = cache._read(db, head)
                trusted = trusted and not saved.get("error") and set(saved["rejected"]) == current
                current.update(saved["rejected"])
            queue = cache.collect(db, head, slot, repo.vision_model)
            for row in queue.items.values():
                if (row["status"] == "rejected" and row.get("opinionOnly") is not True) or row.get("error"):
                    digests.add(row["sha256"])
                elif row["status"] == "revoked":
                    withdrawals[fingerprint(["revocation", row["id"], row["sha256"]])] = row["sha256"]
                if current:
                    for key in current.intersection({row["id"], *cache.veto_claims(row)}):
                        origins[key] = row["sha256"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            trusted = False
    # Never take the intake lock while acquiring the materials reader or the cache lock.
    # The durable veto still applies to manual copies when the official cache
    # or the original official document is missing.
    with reader(intake) if read_only else connection(intake, update=True) as db:
        policy = preview_policy.read(db)
        holds = _holds(db) | portable
        known = dict(db.execute("SELECT key,digest FROM preview_rejections"))
        additions = [(key, origins.get(key, "")) for key in current
                     if key not in known or not known[key] and key in origins]
        if additions:
            if read_only:
                raise preview_continuity.Unavailable()
            # An older scan must not overwrite a concurrent rejection with a missing digest.
            db.executemany("INSERT INTO preview_rejections VALUES(?,?) ON CONFLICT(key) DO UPDATE "
                           "SET digest=excluded.digest WHERE preview_rejections.digest=''", additions)
            known = dict(db.execute("SELECT key,digest FROM preview_rejections"))
        unknown = any(not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                      or key in origins and origins[key] != digest for key, digest in known.items())
        # A broken pre-upgrade cache can contain unsynchronized vetoes.
        # Only the original history may repair this gap. OCR, spreadsheet
        # parsing and new decisions all write a marked replacement.
        sync = db.execute("SELECT ready FROM preview_rejection_sync WHERE id=1").fetchone()
        if not sync or not sync[0]:
            if read_only:
                raise preview_continuity.Unavailable()
            ready = trusted and (not sync or legacy)
            if ready or not sync:
                db.execute("INSERT INTO preview_rejection_sync VALUES(1,?) ON CONFLICT(id) DO UPDATE "
                           "SET ready=1 WHERE excluded.ready=1", (int(ready),))
            unknown |= not ready
        digests.update(row[0] for row in db.execute("SELECT digest FROM preview_disabled"))
    # Never scan the portable database while holding the intake writer. Older
    # editions may be pruned after this point, so commit proof and scope together.
    if not expected <= holds:
        if read_only:
            raise preview_continuity.Unavailable()
        missing = tuple((key, owner) for key, owner in json.loads(content).items() if _seen(key, owner) not in holds)
        try:
            recovered = _recover(repo.path, revision, missing)
        except StaleRevision:
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
            raise preview_continuity.Unavailable() from None
        if additions := recovered - holds:
            with connection(intake, update=True) as db:
                db.executemany("INSERT OR IGNORE INTO preview_revocations VALUES(?)", ((key,) for key in additions))
                holds = _holds(db) | portable
        unknown |= any(_seen(key, owner) not in holds for key, owner in missing)
    digests.update(digest for key, digest in withdrawals.items()
                   if key not in holds or not knowledge_store.preview_blocked(holds, digest, ""))
    banned = frozenset(digests.union(known.values()))
    if not trusted or unknown or not known.keys() <= current:
        return None, banned, unknown, holds, policy
    return (revoked if not current and not banned else revoked | current | banned), banned, False, holds, policy


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return sha256(encode(value).encode()).hexdigest()


def _veto_scopes(scope):
    # The same GIF can be reported as a still by a different reader. Check
    # both labels on every owner, without letting these aliases share grants.
    first = ("图片 总览", "图片 第 1 帧 总览")
    return first if scope in first else (scope,)


@dataclass(frozen=True)
class Frame:
    owner: str
    index: int
    key: str
    label: str
    official: bool
    assets: tuple[str, ...]
    scope: str
    review_assets: tuple[tuple[str, ...], ...]

    def allowed(self, db) -> bool:
        return _state(db, self.key)[1] == "allowed" and not self.rejected(db)

    def rejected(self, db) -> bool:
        # Read in the same transaction as the reference or cursor. A different
        # owner may have failed its review since the view was assembled.
        for aliases in self.review_assets:
            keys = [knowledge_store.preview_hold(digest, scope) for digest in aliases
                    for scope in ("", *_veto_scopes(self.scope or None))]
            if db.execute("SELECT 1 FROM preview_revocations WHERE key IN (SELECT value FROM json_each(?)) LIMIT 1",
                          (encode(keys),)).fetchone():
                return True
        return False


@dataclass(frozen=True)
class View:
    revision: str
    model: str
    policy: preview_policy.Policy
    models: tuple[str, ...]
    rejected: frozenset | None
    banned: frozenset
    unknown: bool
    holds: frozenset[str]
    snapshot: object
    frames: dict[tuple[str, int], Frame]
    exclusions: set[tuple[str, int]]
    blocked: set[str]

    def current(self, db):
        return self.policy == preview_policy.read(db)


def _frames(intake, snapshot, model, *, generation="", models=()):
    from .knowledge_images import RASTER_POLICY
    from .public_review import POLICY

    # Retain the original veto namespace. A new rendering needs a fresh
    # approval and tile cursor, but must still honor a prior rejection.
    strategies = tuple(fingerprint([intake.uid, name, POLICY, "opaque-white-v1",
                                    preview_raster.EDGE, preview_raster._OVERLAP])
                       for name in models or (model,))
    strategy = fingerprint([strategies[0], generation, RASTER_POLICY])

    # Multiple pages and HTML illustrations can share the same asset list.
    @lru_cache(maxsize=64)
    def aliases(digest):
        return tuple(fingerprint(["visual-veto", alias, digest]) for alias in strategies)

    frames = {}
    for official, entries in ((False, snapshot.knowledge), (True, snapshot.official)):
        for owner, item in entries.items():
            source = ([item["binding"]] if official else
                      [item["dataset"], item["name"], item["digest"], item["relatedDigests"]])
            # Approvals and decoded canvases depend on the actual rendering.
            # Vetoes below still follow source bytes and physical positions.
            if not official and "frameSeal" in item:
                source.append(item["frameSeal"])
            groups = {}
            # A safety hold must reach _blocked_frames even when a sibling is missing.
            # A plain omission alone does not veto an independent copy of those bytes.
            omitted = blocked_frames(item) - safety_blocks(item)
            for i, part in enumerate(item["fragments"]):
                label = preview_raster.location(part["location"])
                if not label:
                    continue
                origin = (part.get("url"), part.get("name"), part.get("sha256"), label)
                if origin not in omitted:
                    groups.setdefault(origin, []).append(i)
            for origin, indices in groups.items():
                # A later text segment is still a projection of the first visual on the same page.
                index = next((i for i in indices if item["fragments"][i].get("visual")), None)
                if index is not None:
                    key = fingerprint([strategy, official, owner, source, origin])
                    label = origin[-1]
                    if official:
                        assets = (origin[2],)
                        scope = origin[1] + label if urlsplit(origin[0]).path.lower().endswith(".zip") else label
                    else:
                        # Older HTML copies identify the illustration by ordinal only.
                        # When the mapping is ambiguous, protect all its related bytes.
                        assets = tuple(a["digest"] for a in item["relatedDigests"]) or (item["digest"],)
                        scope = "" if item["relatedDigests"] else preview_raster.veto_scope(label)
                    # The first veto key uses the stable model. Read the old
                    # effort-specific keys for each individual attachment too.
                    review_assets = tuple(map(aliases, assets))
                    frame = Frame(owner, index, key, label, official, assets, scope, review_assets)
                    for i in indices:
                        frames[owner, i] = frame
    return frames


def _blocked_frames(intake, revision, frames, exclusions, banned, holds):
    # The public snapshot intentionally omits withdrawn documents. Their bytes
    # still cannot be shown through a second owner or a new filename.
    with database.reader(intake.repository.path) as db:
        head = database.read_head(db)
        if head.revision != revision or head.pending is not None:
            raise StaleRevision("资料版本已变化")
        restricted = {row[0] for row in db.execute(
            "SELECT DISTINCT digest FROM documents JOIN links USING(version,path) "
            "JOIN assets ON assets.version=links.version AND assets.url=links.url "
            "WHERE documents.version=? AND restriction<>''", (head.active,),
        )}
    restricted.update(banned)
    scopes = {}
    for pos in exclusions:
        if frame := frames.get(pos):
            for asset in frame.assets:
                scopes.setdefault(asset, set()).add(frame.scope)
    return {frame.key for frame in set(frames.values())
            for digest, aliases in zip(frame.assets, frame.review_assets, strict=True)
            for scope in _veto_scopes(frame.scope)
            if any(knowledge_store.preview_blocked(holds, alias, scope) for alias in aliases)
            or digest in restricted or knowledge_store.preview_blocked(holds, digest, scope)
            or digest in scopes and (
                not scope or "" in scopes[digest] or scope in scopes[digest])}


def view(intake, revision, model, *, read_only=False):
    """Per-profile copy of the same filtered, immutable evidence used in MCP search."""
    from vastarmorai_mcp_materials import official_previews
    with intake.preview_lock:
        # Read the verified barrier before taking the materials snapshot.
        # Issuance rechecks it inside the private write transaction.
        try:
            rejected, banned, unknown, holds, policy = _rejections(intake, revision, read_only=read_only)
        except preview_continuity.Unavailable:
            rejected, banned, unknown, holds, policy = None, frozenset(), True, frozenset(), preview_policy.Policy()
        prior = intake.preview_view
        if prior and (prior.revision, prior.model, prior.policy) == (revision, model, policy):
            snapshot, frames, models = prior.snapshot, prior.frames, prior.models
        else:
            source = database.snapshot(intake.repository.path)
            if source.head.revision != revision or source.head.uuid != intake.uid or source.head.pending is not None:
                raise StaleRevision("资料版本已变化")
            snapshot = database_index.build_snapshot(source)
            models = policy.models(model)
            frames = _frames(intake, snapshot, model, generation=policy.generation, models=models)
        if manual := knowledge_store.preview_holds(intake.repository.path, intake.uid):
            holds |= manual
            unknown |= knowledge_store.preview_scope_unknown(manual)
        unknown |= not policy.enabled(model)
        unknown |= getattr(intake, "preview_generation", policy.generation) != policy.generation
        if (prior and prior.snapshot is snapshot and rejected == prior.rejected
                and banned == prior.banned and unknown == prior.unknown and holds == prior.holds):
            return prior
        exclusions = knowledge_previews.blocked(snapshot.knowledge)
        if rejected is None:
            exclusions.update(pos for pos, frame in frames.items() if frame.official)
        else:
            exclusions.update(official_previews.blocked(snapshot, set(rejected)))
        blocked = _blocked_frames(intake, revision, frames, exclusions, banned, holds)
        if unknown:
            blocked.update(frame.key for frame in frames.values())
        intake.preview_view = View(revision, model, policy, models, rejected, banned, unknown, holds, snapshot, frames,
                                   exclusions, blocked)
        return intake.preview_view


def _state(db, key):
    row = db.execute("SELECT cursor,status,failures,stamp FROM preview_reviews WHERE key=?", (key,)).fetchone()
    if not row:
        return 0, "pending", 0
    cursor, status, failures, stamp = row
    if (type(cursor) is not int or cursor < 0 or status not in ("pending", "allowed", "denied", "retry")
            or type(failures) is not int or not 0 <= failures <= 3 or status == "allowed" and not cursor
            or stamp != fingerprint([key, cursor, status, failures])):
        raise ValueError("画面审查状态无效")
    return cursor, status, failures


def _summary(intake, revision, model):
    state = view(intake, revision, model)
    counts = dict(pending=0, allowed=0, denied=0, retry=0, unavailable=not model or state.rejected is None)
    work = []
    if state.unknown:
        counts["unavailable"] = True
        counts["denied"] = len(set(state.frames.values()))
        return counts, work
    with connection(intake) as db:
        if not state.current(db):
            raise StaleRevision("画面审查策略已变化")
        for frame in dict.fromkeys(state.frames.values()):
            cursor, status, failures = _state(db, frame.key)
            if frame.key in state.blocked:
                status = "denied"
            counts[status] += 1
            if model and status in ("pending", "retry") and failures < 3:
                work.append({"owner": frame.owner, "index": frame.index, "key": frame.key,
                             "official": frame.official, "cursor": cursor, "failures": failures})
    return counts, work


def targets(intake, revision: str, model: str) -> list[dict]:
    return _summary(intake, revision, model)[1]


def stats(intake, model: str) -> dict:
    return _summary(intake, intake.repository.head().revision, model)[0]


def save_review(intake, revision: str, model: str, target: dict, cursor: int, status: str) -> None:
    state = view(intake, revision, model)
    frame = state.frames.get((target["owner"], target["index"]))
    if (not model or not frame or frame.key != target["key"] or frame.key in state.blocked
            or status not in ("pending", "allowed", "denied", "retry")
            or type(cursor) is not int or cursor < target["cursor"]
            or status in ("allowed", "pending") and cursor == target["cursor"]):
        raise StaleRevision("资料画面已变化")
    with connection(intake, update=status == "denied") as db:
        if not state.current(db):
            raise StaleRevision("画面审查策略已变化")
        if frame.rejected(db):
            raise StaleRevision("同一画面已被拒绝")
        before, previous, failures = _state(db, frame.key)
        if (before != target["cursor"] or failures != target["failures"] or failures >= 3
                or previous not in ("pending", "retry")):
            raise StaleRevision("审查进度已变化")
        if status == "denied":
            db.executemany("INSERT OR IGNORE INTO preview_revocations VALUES(?)", (
                (key,) for aliases in frame.review_assets for key in knowledge_store.preview_keys(aliases[0], frame.scope)
            ))
        record = [frame.key, cursor, status, failures + int(status == "retry")]
        db.execute("INSERT OR REPLACE INTO preview_reviews VALUES(?,?,?,?,?)", [*record, fingerprint(record)])
