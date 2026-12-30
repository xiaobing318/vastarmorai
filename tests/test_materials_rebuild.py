"""Exercise the real SQLite caches and both deletion sites without network or model processes."""
from __future__ import annotations

from contextlib import asynccontextmanager, closing
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from tests import materials_installed as installed, materials_latency as latency, materials_live as live
from tests import materials_rebuild, materials_recovery
from tests.fixtures import manual_store as samples
from vastarmorai_mcp_materials import database, retrieval, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import repository, vector_cache


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux DEB acceptance")
_ROUTES = ("normal", "latency", "live_index")
_PRE = ("head", "file", "review", "restriction", "model", "dimensions", "mapping", "generation")
_POST = ("head", "review", "model", "checksum", "mapping", "same_generation")
_MODEL = "fixture-rebuild"
_ADMIN = "http://127.0.0.1:12"
_GATEWAY = "http://127.0.0.1:13"


class _Scenario:
    def __init__(self, root):
        home = root / "home"
        config = home / "config/vastarmorai.json"
        state.write_json(config, {})
        self.db = state.data_dir(config, base=home / "data") / "materials.sqlite3"
        seed = root / "seed" / samples._KEY
        seed.parent.mkdir(parents=True)
        seed.write_text(samples._DOC, encoding="utf-8")
        self.repo = repository.Repository(self.db)
        self.repo.initialize(root / "seed")
        samples._publish(self.repo, samples._request(self.repo))
        self.document, = build_snapshot(self.repo.snapshot()).documents
        self.cache = vector_store.cache_path(self.db)
        self.folder = state.state_dir(config, base=home / "state")
        self.runtime = dict(runId="c"*32, configPath=str(config), status="running", supervisor=dict(pid=2, createTime=2),
                            endpoints=dict(admin=_ADMIN, gateway=_GATEWAY), processes=dict(llama=dict(pid=3, createTime=3)))
        self.descriptor = self.folder / self.runtime["runId"] / "materials-embedding.json"
        key = self.descriptor.with_name("materials-embedding-0123456789abcdef.key")
        self.worker(EmbeddingSettings(14, "a"*64, 4, 4., "test", str(key), 3))
        self.build()
        self.original = self.generation
        self.pre = self.post = ""
        self.latency = self.triggered = self.removed = self.paused = False
        self.requests = self.queries = 0

    def worker(self, spec):
        self.spec = spec
        self.runtime["processes"]["embedding"] = dict(pid=spec.pid, createTime=spec.started, port=spec.port,
                                                      ownershipToken=str(spec.pid), name="embedding")
        state.write_json(self.descriptor, asdict(spec))
        state.write_state(self.folder, self.runtime)

    def build(self):
        snap = self.repo.snapshot()
        target = vector_store.manifest(snap.head.revision, build_snapshot(snap).documents, self.spec)
        self.generation, reuse = vector_cache.prepare(self.cache, target)
        vector = retrieval.checked_vector([1] + [0] * (self.spec.dimensions - 1))
        for key in target.prompts.keys() - reuse:
            vector_cache.put(self.cache, target, self.generation, key, vector)
        vector_cache.finish(self.cache, target, self.generation)
        self.total = len(target.prompts)

    def change(self, kind):
        if kind == "head":
            samples._publish(self.repo, samples._request(self.repo, data=b"another"))
        elif kind in ("review", "restriction"):
            with closing(sqlite3.connect(self.db)) as conn, conn:
                version = database.read_head(conn).active
                row = (version, samples._PATH)
                if kind == "review":
                    text, = conn.execute("SELECT source FROM documents WHERE version=? AND path=?", row).fetchone()
                    source = json.loads(text)
                    item = source["knowledge"]
                    item["fragments"][0]["rejected"] = ["held"]
                    item["stamp"] = database.pair_stamp(item)
                    conn.execute("UPDATE documents SET source=? WHERE version=? AND path=?", (json.dumps(source), *row))
                else:
                    conn.execute("UPDATE documents SET restriction='held' WHERE version=? AND path=?", row)
                repository._seal(conn, version)
        elif kind == "file":
            other = self.cache.with_suffix(".replacement")
            shutil.copyfile(self.cache, other)
            os.replace(other, self.cache)
            marker = self.cache.with_suffix(".registration.json")
            state.write_json(marker, {**vector_store.registration(marker), "inode": self.cache.stat().st_ino})
        elif kind == "model":
            self.worker(replace(self.spec, digest="b"*64))
        elif kind == "dimensions":
            self.worker(replace(self.spec, dimensions=4))
        elif kind == "run":
            self.runtime.update(runId="e"*32)
            self.descriptor = self.folder / self.runtime["runId"] / self.descriptor.name
            self.worker(self.spec)
        elif kind == "registration":
            marker = self.cache.with_suffix(".registration.json")
            state.write_json(marker, vector_store.registration(marker))
        elif kind == "db_registration":
            marker = self.db.with_suffix(".registration.json")
            state.write_json(marker, state.read_json(marker))
        elif kind == "link":
            self.cache.with_suffix(".other").hardlink_to(self.cache)
        elif kind == "directory":
            parent = self.cache.parent
            old = parent.with_name("old")
            parent.rename(old)
            parent.mkdir()
            for file in old.iterdir():
                file.rename(parent / file.name)

    def damage(self, kind):
        with closing(sqlite3.connect(self.cache)) as conn, conn:
            if kind == "mapping":
                conn.execute("UPDATE vectors SET digest=? WHERE digest=(SELECT min(digest) FROM vectors)", ("e"*64,))
            elif kind == "checksum":
                conn.execute("UPDATE vectors SET checksum=X'00'")
            elif kind in ("generation", "same_generation"):
                conn.execute("UPDATE metadata SET generation=?", (self.original if kind == "same_generation" else "f"*32,))

    def baseline(self):
        assert not self.triggered
        self.triggered = True
        self.change(self.pre)
        if self.pre in ("head", "model", "dimensions"):
            self.build()
        self.damage(self.pre)
        self.at_delete = self.cache.stat()

    def status(self, _):
        if self.triggered and self.pre == "during_status":
            self.change("run")
        if self.triggered and not self.cache.exists():
            assert not self.removed
            self.removed = True
            self.change(self.post)
            self.build()
            self.damage(self.post)
        return dict(running=False, revision=self.repo.head().revision, hybridStatus="ready",
                    visionStatus="ready", reasoning={"ready": True, "multimodal": True},
                    publicPreview={"unavailable": False},
                    indexProgress=dict(total=self.total, done=self.total), embeddingModel=self.spec.model,
                    embeddingDimensions=self.spec.dimensions, embeddingDevice="cpu", embeddingReason="")

    def request(self, _, model):
        assert model == _MODEL
        self.requests += 1
        if self.requests == latency.TRIALS + 1:
            self.baseline()
        return str(self.requests), 10.

    def entries(self, _, *, run_id, unique=None):
        assert run_id == "c" * 32
        if unique is None:
            return {"last": (0, latency.IDLE_SECONDS * 10**9, 1, 2)}
        assert unique == {str(i) for i in range(2, latency.TRIALS + 2)}
        return {str(i): (2*i, 2*i + 1, 2*i, 2*i + 1) for i in range(2, self.requests + 1)}

    def embedding(self, *_, **kw):
        width = self.spec.dimensions
        if not self.latency:
            self.baseline()
        return [[1.] * width]

    @asynccontextmanager
    async def connect(self, *_):
        async def call(name, args):
            assert name == "get_products_info" and args == {"query": self.document.title}
            self.queries += 1
            head = self.repo.head()
            stale = self.post == "reply" and self.removed
            if self.post == "late_review" and self.removed:
                self.change("review")
            row = dict(relativePath=self.document.relative_path, sourceUrl=self.document.source_url, content="found")
            if self.removed and self.post == "wrong_path":
                row["relativePath"] = "Products/other.md"
            if self.removed and self.post == "wrong_source":
                row["sourceUrl"] = "https://example.invalid/"
            if self.removed and self.post == "no_content":
                row["content"] = " "
            lost = self.post == "lost" and self.removed
            return SimpleNamespace(isError=False, structuredContent=dict(
                materialsVersion=head.active + (self.post == "version" and self.removed), materialsEpoch=head.epoch + stale,
                status="no_results" if lost else "ok", results=[] if lost else [row]))
        yield SimpleNamespace(session=SimpleNamespace(call_tool=call))

    def launch(self, route, *, fault=False):
        self.latency = route != "normal"
        client = SimpleNamespace(base_url=_ADMIN)
        if route == "live_index":
            live.latency(client, _GATEWAY, self.db, "", "index", model=_MODEL)
            return 0
        args = SimpleNamespace(model=_MODEL, latency=self.latency, start_request="test", probe_timeout=fault)
        document = installed._reader_document(self.db, self.repo.head())
        return installed.verify_hybrid(client, _GATEWAY, self.db, document, "", args)


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(installed, "_INITIALIZED", {})
    with installed.temporary_workspace(tmp_path / "重建 空间", "materials-live-") as work:
        root = Path(work) / "stack"
        installed._INITIALIZED[root] = installed._prepare_profile(root, False)
        case = _Scenario(root)
        monkeypatch.setattr(installed, "status", case.status)
        monkeypatch.setattr(live, "status", case.status)
        monkeypatch.setattr(installed.processes, "is_alive", lambda _: True)
        monkeypatch.setattr(installed.processes, "listener_ownership", lambda *a, **kw: "owned")
        monkeypatch.setattr(installed.customer_stack, "connect", case.connect)
        monkeypatch.setattr(installed.httpx.Client, "post", lambda *a, **kw: SimpleNamespace(status_code=401))
        monkeypatch.setattr(installed, "request_embeddings", case.embedding)
        monkeypatch.setattr(latency, "_request", case.request)
        monkeypatch.setattr(latency, "_wait_for_chunk", lambda *_: 1)
        monkeypatch.setattr(latency, "_server_idle", lambda _: True)
        monkeypatch.setattr(latency, "startup_verified", lambda *_: True)
        monkeypatch.setattr(latency, "status", lambda _: dict(hybridStatus="paused", indexProgress=dict(done=1)))
        monkeypatch.setattr(latency, "_busy_stream", lambda *_: (1, "last"))
        monkeypatch.setattr(latency, "_check_trace", lambda _, ids, *, run_id, model, timeout_seconds, idle_seconds,
                            stream_id, worker: (
            run_id == "c" * 32 and model == _MODEL and stream_id == "last" and worker == 4 and len(ids) == 20
            and timeout_seconds == case.spec.background_timeout_seconds and idle_seconds == latency.IDLE_SECONDS))
        monkeypatch.setattr(latency, "_entries", case.entries)
        yield case


@pytest.mark.parametrize("route", _ROUTES)
def test_stable_generation_replaced(scenario, route):
    assert scenario.launch(route) == 0
    assert scenario.triggered and scenario.removed and scenario.original != scenario.generation
    assert scenario.queries == (0 if route == "live_index" else 2)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("drift", _PRE)
def test_drift_before_unlink_retains_cache(scenario, route, drift):
    scenario.pre = drift
    with pytest.raises(ValueError):
        scenario.launch(route)
    assert scenario.triggered and not scenario.removed and os.path.samestat(scenario.at_delete, scenario.cache.stat())
    assert scenario.requests == (0 if route == "normal" else 21)


@pytest.mark.parametrize("drift", ["run", "during_status", "registration", "db_registration", "link", "directory"])
def test_private_ownership_unchanged(scenario, drift):
    scenario.pre = drift
    with pytest.raises(ValueError):
        scenario.launch("latency")
    assert scenario.triggered and os.path.samestat(scenario.at_delete, scenario.cache.stat())


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("drift", _POST)
def test_rebuild_rejects_changed_rows_or_target(scenario, route, drift):
    scenario.post = drift
    with pytest.raises(ValueError):
        scenario.launch(route)
    assert scenario.removed


@pytest.mark.parametrize("route", ["normal", "latency"])
@pytest.mark.parametrize("drift", ["reply", "version", "lost", "late_review", "wrong_path", "wrong_source", "no_content"])
def test_rebuild_requires_matching_recall(scenario, route, drift):
    scenario.post = drift
    with pytest.raises((ValueError, AssertionError)):
        scenario.launch(route)
    assert scenario.removed and scenario.queries == 2


@pytest.mark.parametrize("fault", [
    "verified", "wrong_pid", "same_worker", "wrong_model", "no_trace", "wrong_owner", "wrong_token", "wrong_run"
])
def test_fault_recovery_requires_the_verified_replacement(scenario, monkeypatch, fault):
    def stall(home, runtime, timeout_seconds):
        assert timeout_seconds == scenario.spec.background_timeout_seconds
        pid = 8 if fault == "wrong_pid" else 9
        trace = [(10, "dispatch", 0), (15, "sent", scenario.spec.pid), (1_975_000_111, "interrupted", 0),
                 (2_201_000_000, "retired", 4), (4_201_000_000, "loading", pid),
                 (5_201_000_000, "loaded", pid), (6_201_000_000, "dispatch", 0)]
        for run in (runtime["runId"], "e"*32):
            entries = trace if (run == runtime["runId"]) == (fault != "no_trace") else [trace[-1]]
            path = home / "state/logs" / run / "supervisor.log"
            path.parent.mkdir(parents=True)
            path.write_text("".join(f"materials-index {kind} monotonic_ns={at} pid={child}\n"
                                    for at, kind, child in entries), encoding="utf-8")
        if fault != "same_worker":
            scenario.worker(replace(scenario.spec, pid=9, started=9., port=15))
        if fault == "wrong_model":
            scenario.worker(replace(scenario.spec, digest="c"*64))
        if fault == "wrong_run":
            scenario.change("run")
        return 100

    monkeypatch.setattr(materials_recovery, "_stall", stall)
    monkeypatch.setattr(materials_recovery.processes, "identity_state", lambda _: "dead")
    monkeypatch.setattr(materials_rebuild, "Process", lambda pid: SimpleNamespace(
        ppid=lambda: 22 if fault == "wrong_owner" else 2,
        environ=lambda: {"VASTARMORAI_PROCESS_TOKEN": "wrong" if fault == "wrong_token" else str(pid)},
    ))
    if fault in ("verified", "no_trace"):
        assert scenario.launch("latency", fault=True) == int(fault == "no_trace")
    else:
        with pytest.raises(ValueError):
            scenario.launch("latency", fault=True)
