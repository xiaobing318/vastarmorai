"""Import both backup formats into independent, authenticated loopback stacks."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import secrets
import time

from tests import customer_stack, materials_installed as installed, materials_scenarios as cases
from tests import materials_versions as versions, materials_visuals as visuals, pixel_permissions
from tests import preview_protocol, preview_samples
from tests.knowledge_formats import _isolated
from tests.knowledge_live import _BASE, _records, _status
from tests.materials_live import show
from vastarmorai_mcp_materials import database, knowledge_vectors, vector_store
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager.materials_sync import knowledge_verify
from vastarmorai_service_manager.materials_sync.repository import Repository


def export(client, db: Path, root: Path) -> dict[str, Path]:
    head = database.head(db)
    assert len(versions.catalog(client)["items"]) > 1
    files = {"单版": root / "单版.sqlite3", "全部版本": root / "全部版本.sqlite3"}
    for label, target in files.items():
        versions.save_snapshot(client, db, target, selected=head.active if label == "单版" else None)
        assert database.head(db) == head
    assert len({head.uuid, *(database.head(f).uuid for f in files.values())}) == 3
    return files


def _action(client, db, uid, name, **options):
    head = database.head(db)
    before = _status(client)
    assert head.pending is None and before["revision"] == head.revision
    existing = {j["id"] for j in before["jobs"]}
    # Revoking a record first restricts all retained copies, then publishes the reviewed version.
    # Withdrawing the whole file needs only the first transaction.
    expected = replace(head, epoch=head.epoch + 1)
    if name == "revoke":
        with database.reader(db) as conn:
            last, = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchone()
        expected = replace(expected, active=last + 1, previous=head.active,
                           operation=head.operation + 1, epoch=head.epoch + 2)
    else:
        assert name == "withdraw"
    body = {"id": uid, "action": name, "revision": head.revision, **options}
    response = client.post(_BASE + "action", json=body).raise_for_status()
    assert response.json()["ok"]
    deadline = time.monotonic() + 180
    ticket = None
    while time.monotonic() < deadline:
        current = _status(client)
        job, = [j for j in current["jobs"] if j["id"] not in existing and j["action"] == name]
        if ticket is None:
            ticket = job["id"]
        assert ticket == job["id"]
        if job["status"] == "completed":
            assert job["done"] == job["total"] == 1
            assert current["revision"] == expected.revision and database.head(db) == expected
            assert client.post(_BASE + "action", json=body).status_code == 409
            return expected
        assert job["status"] in {"queued", "running"}, (name, job["status"])
        time.sleep(.25)
    raise TimeoutError(f"迁入后等待 {name} 版本超时")


def _partial(db, source, uid, original, previous):
    item = source.knowledge[uid]
    part, = item["fragments"]
    assert visuals.record_positions(part, _records(original)) == [1]
    snapshot = build_snapshot(source)
    head = source.head
    plan = visuals.plan_for(db, source, snapshot, visuals._embedding(db, True))
    paths = vector_store.load(knowledge_vectors.cache_path(db), plan.target)
    keys = [key for path in paths if path.startswith(uid + "/") for key in plan.target.documents[path]]
    assert keys and all(key not in plan.images for key in keys)
    prompts = "\n".join(plan.target.prompts[k] for k in keys)
    assert "R8301 2卡" in prompts and "R8301 1卡" not in prompts
    payload = dict(revision=head.revision, id=uid, index=0, stamp=item["stamp"], query=preview_samples.EXACT,
                   deadline=time.monotonic() + 30, records=part["recordRefs"])
    repo = Repository(db)
    permits = pixel_permissions.current(db, head.revision)
    assert not permits.key(head.revision, uid, item, 0), "部分核准后仍存在画面授权"
    prompt, pixels, count = knowledge_verify._prepare(repo, payload, permits=permits)
    assert count and not pixels and "158.2" in prompt and "126.4" not in prompt
    for stale in (dict(records=previous["fragments"][0]["recordRefs"]), dict(stamp=previous["stamp"])):
        try:
            knowledge_verify._prepare(repo, payload | stale, permits=permits)
        except ValueError:
            continue
        raise AssertionError("撤销后旧位置或旧副本仍可进入即时核读")


async def _read(gateway, model, head, ref, *, withdrawn=False):
    positive = preview_samples.cases()[0]
    values = () if withdrawn else positive.values[1:]
    case = replace(positive, values=values, kind="")
    for reader in (installed._PRIMARY, installed._SECOND):
        async with customer_stack.connect(gateway, model, reader=reader) as chat:
            if reader == installed._PRIMARY:
                await preview_protocol.unavailable(chat.session, ref)
            reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": case.query})
            assert not preview_protocol.manifest(reply, case, head)
            lines = [line for row in reply.structuredContent["results"] for line in row["content"].splitlines()]
            assert not any(positive.values[0] in line for line in lines)
            if not withdrawn:
                preview_protocol._measurements(lines, "R8301", values, start=2)


def verify(cli, root, args, files):
    samples = preview_samples.samples()
    for label, backup in files.items():
        expected = database.snapshot(backup)
        key = secrets.token_urlsafe(24)
        with installed.deployment(cli, root / ("迁入 " + label), args, backup, key=key,
                                  model_name=args.model) as (client, gateway, db, _):
            _isolated(client, gateway, db)
            cases.restart(client, gateway, db, args.model, key, "auto")
            cases._ready(client, db, True)
            assert database.snapshot(db) == expected
            count = len(versions.catalog(client)["items"])
            assert count == 1 if label == "单版" else count > 1
            held = visuals.review_pair(db, expected.head, samples, hybrid=True)
            ref = asyncio.run(cases.evidence.preview(gateway, args.model, expected.head, samples, held=held))
            original, = [e for e in expected.knowledge.values() if e["name"] == "baseline.png"]
            uid = original["id"]
            head = _action(client, db, uid, "revoke", kind="record", fragment=0, fact=0)
            cases._ready(client, db, True)
            source = database.snapshot(db)
            assert source.head == head
            _partial(db, source, uid, samples[original["name"]], original)
            asyncio.run(_read(gateway, args.model, head, ref))
            head = _action(client, db, uid, "withdraw")
            cases._ready(client, db, True)
            assert uid not in database.snapshot(db).knowledge and head == database.head(db)
            asyncio.run(_read(gateway, args.model, head, ref, withdrawn=True))
            show({"migration": label, "originalVersions": count, "retainedIndex": 1, "verifiedReaders": 2,
                  "oldReferenceRejected": True, "originalWithoutPixels": True, "withdrawn": True})
