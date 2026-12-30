"""Pin the private catalog before probing and verify the same publication through the last read."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, ExitStack
from dataclasses import dataclass, fields, replace
import os
from pathlib import Path
import re
import sqlite3
import stat

from psutil import Process

from scripts.temporary_workspace import _directory_id, _local
from vastarmorai_mcp_materials import database, knowledge_vectors, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_runtime.paths import ordinary_path
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.materials_sync import (
    knowledge_intake, knowledge_store, ownership, preview_continuity, repository,
)


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(f"Cannot verify a fixed catalog rebuild: {reason}")


def _file(path: Path) -> os.stat_result:
    info = database.checked_file(path).lstat()
    _check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_ino
           and info.st_uid == os.geteuid(), "unexpected owner or link")
    return info


def _stamp(cache: Path) -> tuple:
    info = _file(cache)
    marker = _local(cache.with_suffix(".registration.json"))
    stamp = vector_store.stamp(cache)
    _check(stamp == (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns),
           "cache replaced during registration check")
    return stamp, marker.st_dev, marker.st_ino, marker.st_ctime_ns


def _catalog(cache: Path, target: vector_store.Manifest) -> tuple[str, tuple]:
    stamp = _stamp(cache)
    with closing(sqlite3.connect(ordinary_path(cache).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        vector_store.check_format(conn)
        row = conn.execute("SELECT generation,revision,model,manifest,total,ready FROM metadata WHERE id=1").fetchone()
        _check(bool(row) and vector_store.valid_generation(row[0]) and row[1:] == (*target.identity, 1),
               "metadata does not match the fixed manifest")
        vector_store.check_rows(conn, target)
    _check(stamp == _stamp(cache), "cache moved during validation")
    return row[0], stamp


def _vetoes(path: Path, head: database.Head):
    queue = knowledge_intake._queue(path, head.uuid)
    if not queue.exists():
        _check(not preview_continuity.path(queue).exists(), "missing private review history")
        return None
    _file(queue)
    with closing(sqlite3.connect(ordinary_path(queue).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        _check(conn.execute("SELECT * FROM owner").fetchall() == [knowledge_intake._owner(queue, head.uuid)],
               "foreign private queue")
        return preview_continuity.verify(conn, queue)


def _publication(path: Path, head: database.Head) -> tuple:
    proof = _file(path.with_suffix(".registration.json"))
    marker = ownership.registration(path)
    _check(marker and ownership.registered(path, marker) and marker["uuid"] == head.uuid,
           "unregistered database")
    with database.reader(path) as conn:
        _check(database.read_head(conn) == head and head.pending is None, "publication changed")
        # The version digest covers both sources' complete JSON (including fragment reviews),
        # restrictions, primary text, attachment references, identities and review flags.
        repository._check_version(conn, head.active)
        repository._check_revocations(conn, head.active)
        seal = conn.execute("SELECT digest FROM versions WHERE id=? AND confirmed=1", (head.active,)).fetchone()
        _check(bool(seal), "unconfirmed publication")
        denied = conn.execute("SELECT content FROM maintenance WHERE name='revokedReviews'").fetchone()
        holds = knowledge_store.local_holds(conn, marker)
        saved = knowledge_store._saved_holds(conn)
    return seal, denied, holds, saved, marker, proof.st_dev, proof.st_ino, _vetoes(path, head)


@dataclass(frozen=True)
class _Target:
    owner: tuple
    worker: tuple
    head: database.Head
    publication: tuple
    settings: EmbeddingSettings
    documents: vector_store.Manifest
    knowledge: knowledge_vectors.Plan


class Rebuild:
    """One Linux test deployment, one frozen target and one catalog deletion."""

    def __init__(self, db: Path, gateway: str, admin: str, profile: Callable[[], tuple],
                 status: Callable[[], dict], ready: tuple[str, int]):
        self.db, self.cache = db, vector_store.cache_path(db)
        self.gateway, self.admin = gateway, admin
        self.profile, self.status = profile, status
        self.runtime = None
        self.target, self.original = self._sample()
        _check(ready == (self.original[0], len(self.target.documents.prompts)), "initial index raced")
        self.removed = False
        self.replacement = None

    def _runtime(self) -> tuple:
        identity = self.profile()
        home = ordinary_path(self.db.parents[2])
        config = home / "config/vastarmorai.json"
        _check(self.db == state.data_dir(config, base=home / "data") / "materials.sqlite3"
               and self.cache == self.db.parents[2] / "cache" / self.db.parent.name / vector_store.FILENAME,
               "profile mismatch")
        db = _file(self.db)
        folder = state.state_dir(config, base=home / "state")
        rt = state.read_state(folder)
        _check(rt and rt["status"] == "running" and re.fullmatch("[0-9a-f]{32}", rt["runId"])
               and rt["configPath"] == str(config) and rt["endpoints"]["gateway"] == self.gateway
               and rt["endpoints"]["admin"] == self.admin and "embedding" not in rt["endpoints"],
               "wrong runtime")
        emb = rt["processes"]["embedding"]
        owners = (rt["supervisor"], rt["processes"]["llama"], emb)
        _check(all(map(processes.is_alive, owners))
               and processes.listener_ownership("127.0.0.1", emb["port"], emb, expected_pid=emb["pid"]) == "owned",
               "worker changed")
        descriptor = folder / rt["runId"] / "materials-embedding.json"
        _file(descriptor)
        settings = EmbeddingSettings(**state.read_json(descriptor))
        _check((settings.pid, settings.port, settings.started) == (emb["pid"], emb["port"], emb["createTime"]),
               "embedding owner")
        if self.runtime is None:
            self.runtime = rt
        supervisor, llama, worker = ((p["pid"], p["createTime"], p.get("ownershipToken")) for p in owners)
        return (identity, db.st_dev, db.st_ino, _directory_id(self.db.parent), _directory_id(self.cache.parent),
                rt["runId"], supervisor, llama), worker, settings

    def _sample(self) -> tuple[_Target, tuple]:
        from tests import pixel_permissions

        owner, worker, settings = self._runtime()
        stamp = _stamp(self.cache)
        current = self.status()
        source = database.snapshot(self.db)
        head = source.head
        view = build_snapshot(source)
        documents = vector_store.manifest(head.revision, view.documents, settings)
        knowledge = knowledge_vectors.plan(head.revision, source.knowledge, settings, official=view.official,
                                            permits=pixel_permissions.current(self.db, head.revision))
        progress = current["indexProgress"]
        _check(current["hybridStatus"] == "ready" and current["revision"] == head.revision
               and current["embeddingModel"] == settings.model and current["embeddingDimensions"] == settings.dimensions
               and progress["done"] == progress["total"] == len(documents.prompts) > 0, "index status")
        generation, verified = _catalog(self.cache, documents)
        _check(self._runtime() == (owner, worker, settings), "runtime changed during validation")
        publication = _publication(self.db, head)
        _check(stamp == verified == _stamp(self.cache) and database.head(self.db) == head, "unstable sample")
        return _Target(owner, worker, head, publication, settings, documents, knowledge), (generation, verified)

    def remove(self) -> None:
        _check(not self.removed, "second deletion")
        self.profile()
        _check(_stamp(self.cache) == self.original[1], "cache replaced before opening")
        with ExitStack() as stack:
            folder = os.open(self.cache.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
            stack.callback(os.close, folder)
            file = os.open(self.cache.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            stack.callback(os.close, file)
            _check(self._sample() == (self.target, self.original), "target or file changed before deletion")
            info = os.fstat(file)
            stamp = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
            _check(stamp == self.original[1][0] and info.st_uid == os.geteuid()
                   and os.path.samestat(os.fstat(folder), self.cache.parent.lstat())
                   and os.path.samestat(info, os.stat(self.cache.name, dir_fd=folder, follow_symlinks=False))
                   and info.st_nlink == 1 and database.head(self.db) == self.target.head
                   and _stamp(self.cache) == self.original[1], "cache replaced before deletion")
            os.unlink(self.cache.name, dir_fd=folder)
            self.removed = True
            _check(os.fstat(file).st_nlink == 0, "unexpected deletion")

    def verify(self, ready: tuple[str, int], recovered_pid: int | None = None) -> None:
        target, current = self._sample()
        expected = self.target
        if recovered_pid is not None:
            # The explicit timeout probe retires one embedding service. Keep the supervisor,
            # main model, embedding weights, dimensions and all published inputs fixed.
            old, new = expected.settings, target.settings
            _check(type(recovered_pid) is int and new.pid == recovered_pid != old.pid and new.started > old.started
                   and target.worker[2] and target.worker[2] != expected.worker[2], "unconfirmed embedding recovery")
            process = Process(recovered_pid)
            _check(process.ppid() == self.runtime["supervisor"]["pid"]
                   and process.environ().get("VASTARMORAI_PROCESS_TOKEN") == target.worker[2],
                   "foreign replacement process")
            expected = replace(expected, worker=target.worker, settings=replace(
                old, pid=new.pid, started=new.started, port=new.port, api_key_file=new.api_key_file))
        _check(self.removed, "catalog deletion was not confirmed")
        # Include only field names. Targets contain private prompts and credentials.
        changed = [f.name for f in fields(target) if getattr(target, f.name) != getattr(expected, f.name)]
        _check(not changed, f"rebuild target changed ({', '.join(changed)})")
        _check(ready == (current[0], len(target.documents.prompts)), "index generation or size changed")
        _check(current[0] != self.original[0], "index generation was reused")
        _check(current[1][0] != self.original[1][0], "index file was reused")
        if self.replacement is None:
            self.replacement = target, current
        _check((target, current) == self.replacement, "catalog changed during retrieval")
