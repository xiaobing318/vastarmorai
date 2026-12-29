"""Current-edition manual deletion and compensation through the normal reader cutover."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import database

from . import catalog, knowledge_decisions, knowledge_store as store, knowledge_undo, originals, ownership, preview_refs
from .schema import encode

if TYPE_CHECKING:
    from .knowledge_intake import Intake
    from .publisher import Activation, Publisher
    from .repository import Repository
    from .scheduler import Scheduler


class Conflict(RuntimeError):
    """The target is busy or a later edit must be resolved by an administrator."""

    def __init__(self, message: str, conflicts: dict[str, str] | None = None):
        super().__init__(message)
        self.conflicts = conflicts or {}
        self.issue = "items" if conflicts else "publish"


def _scope(repository: Repository, body: dict) -> tuple[database.Head, dict[str, str]]:
    scope = body.get("scope")
    fields = {"scope", "revision", "dataset"}
    if scope == "entry":
        fields.add("id")
    if (scope not in ("entry", "dataset") or body.keys() != fields
            or not all(isinstance(v, str) and v.strip() for v in body.values())):
        raise ValueError("请选择要删除的资料集或单份资料")
    path = store._path(body["id"]) if scope == "entry" else None
    with database.reader(repository.path) as db:
        head, version = catalog.selection(db, None, body["revision"])
        target = "AND path=?" if path else ""
        rows = db.execute(
            "SELECT identity FROM documents JOIN identities USING(version,path) "
            "WHERE version=? AND section='Knowledge' AND json_extract(source,'$.knowledge.dataset')=? "
            + target, (version, body["dataset"], path) if path else (version, body["dataset"]),
        )
        owners = {uid: body["dataset"] for uid, in rows}
    if not owners or path and set(owners) != {body["id"]}:
        raise ValueError("当前资料集没有匹配的录入资料")
    return head, owners


def remove(scheduler: Scheduler, body: dict, *, preview: bool) -> dict:
    """Both requests resolve the full scope on the server, using the same pinned revision."""
    repository = scheduler.repository
    head, owners = _scope(repository, body)
    guard = partial(scheduler.intake.guard_removal, body["dataset"], set(owners), entire=body["scope"] == "dataset")
    with guard():
        catalog.ensure(repository.path, revision=head.revision)
    if preview:
        return {**body, "count": len(owners)}
    try:
        with scheduler.knowledge_work(publish=True):
            report = _publish(repository, scheduler.publisher, scheduler.intake, head, owners,
                              scheduler._cancelled, guard)
    except CancelledError:
        raise Conflict("资料库正在更新或停止，请稍后重试") from None
    return {"ok": True, "count": len(owners), "revision": report["revision"]}


def inspect_members(db, head, expected, before=None):
    """Compare only the requested pairs in the caller's pinned publication."""
    rows = db.execute(
        "SELECT identity,json_extract(source,'$.knowledge.dataset'),json_extract(source,'$.knowledge.stamp'),"
        "restriction "
        "FROM documents JOIN identities USING(version,path) "
        "WHERE version=? AND identity IN (SELECT value FROM json_each(?)) "
        "AND section='Knowledge'", (head.active, encode(list(expected))),
    )
    owners, conflicts = {}, dict.fromkeys(expected, "missing")
    for uid, dataset, stamp, restriction in rows:
        if restriction:
            conflicts[uid] = "restricted"
        elif expected[uid] != stamp:
            conflicts[uid] = "changed"
        else:
            owners[uid] = dataset
            del conflicts[uid]
    if isinstance(before, knowledge_undo.Originals):
        try:
            before.verify_head(db, head)
        except knowledge_undo.Rollback as exc:
            # A rollback can also explain which original members are now absent.
            exc.conflicts = conflicts
            raise
    return owners, conflicts


def restore(repository: Repository, publisher: Publisher, before: Mapping[str, dict | None],
            expected: dict[str, str], cancelled: Callable[[], bool], *, activation: Activation, intake: Intake) -> dict:
    """Check every affected pair before restoring any. The caller owns the scheduler's write slot."""
    if not expected or set(before) != expected.keys():
        raise ValueError("撤销快照范围不完整")
    with database.reader(repository.path) as db:
        head = database.read_head(db)
        owners, conflicts = inspect_members(db, head, expected, before)
        if conflicts:
            raise Conflict("本批资料已被再次修改、撤下或删除，无法自动撤销", conflicts)
        holds = store.local_holds(db, ownership.registration(repository.path) or {})
        evidence = knowledge_decisions.history(db, holds=holds)
    return _publish(repository, publisher, intake, head, owners, cancelled, activation,
                    before=before, holds=holds, evidence=evidence)


def _recover(repository, saved, uid, dataset, holds, assets, links, sources, restrictions, cancelled, evidence) -> str:
    """Recover one pair at a time. Preserve its publication time and apply current safety decisions."""
    item = {key: value for key, value in saved.items()
            if key not in ("revision", "version", "restriction", "data", "related", "_frames")}
    if item["id"] != uid or item["dataset"] != dataset or database.pair_stamp(item) != item["stamp"]:
        raise ValueError("撤销快照与资料归属或摘要不匹配")
    path = store._path(uid)
    blobs = {}
    digests = item["relatedDigests"]
    links[path] = store._attachments(item, saved, assets, blobs)
    if item["relatedDigests"] != digests:
        raise ValueError("撤销快照与关联原件不匹配")
    originals.put_blobs(repository.path, blobs.values(), cancelled)
    if "frameSet" in item:
        from . import knowledge_frames

        knowledge_frames.put(repository.path, saved, cancelled)
    reason = saved["restriction"]
    if holds.get(store._hash(uid), 0) >= item["publishedAt"]:
        reason = reason or store._RESTRICTED
    restrictions[path] = reason
    # Keep the private snapshot intact even if the candidate never passes preload.
    for field in ("fragments", "reviewVetoes", "skipDetails"):
        if field in item:
            item[field] = deepcopy(item[field])
    store._remove(item, holds, evidence, saved["data"])
    sources[path] = store._source(item)
    return database.pair_raw(item)


def _publish(repository, publisher, intake, head, owners, cancelled, activation, *,
             before=None, holds=None, evidence=None) -> dict:
    @contextmanager
    def cutover():
        # The supervisor owns the configuration lock. Recheck the private queue under
        # the batch mutex and invalidate old references while the candidate is pending.
        with activation() as receipt:
            preview_refs.invalidate(intake, owners)
            yield receipt

    if cancelled():
        raise CancelledError
    targets = publisher.capture()
    report = {"complete": True, "counts": {"records": len(owners)}}
    datasets = {store._path(uid): name for uid, name in owners.items()}
    changes = dict.fromkeys(datasets)
    sources, assets, links, restrictions = {}, {}, {}, {}
    version = None
    try:
        if before is not None:
            for uid, dataset in owners.items():
                if cancelled():
                    raise CancelledError
                saved = before[uid]
                if saved is not None:
                    changes[store._path(uid)] = _recover(repository, saved, uid, dataset, holds, assets, links,
                                                         sources, restrictions, cancelled, evidence)
                    del saved
        if cancelled():
            raise CancelledError
        if isinstance(before, knowledge_undo.Originals):
            before.destinations(head, sources, restrictions)
        version = repository.stage_removal(head.active, changes, expected_revision=head.revision, datasets=datasets,
                                           sources=sources, assets=assets, links=links, restrictions=restrictions)
        publisher.publish(targets, head.active, version, cancelled, task=None, report=report, activation=cutover)
    except BaseException:
        if version is not None:
            repository.discard(version)
        raise
    finally:
        originals.prune_blobs(repository.path)
    return {**report, "revision": repository.head().revision}
