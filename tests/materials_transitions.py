"""Correlate in-flight preference changes with discarded lanes and their completed replacements."""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import zlib

from tests import customer_stack, knowledge_samples as media, materials_evidence as evidence
from tests import materials_latency, materials_scenarios as cases, materials_stages as stages
from tests import materials_visuals, preview_protocol, preview_samples
from tests.knowledge_live import _BASE, _records, _status
from tests.materials_live import _runtime, show
from tests.materials_versions import status
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL


def _scans():
    page = media._pdf("0.77 g BT /F 19 Tf 18 76 Td (ALDER ECO flow: 54 L/min) Tj ET")
    rendered = preview_samples.page(page, 1, size=(720, 360))
    faint = media._pdf("q 360 0 0 180 0 0 cm /I Do Q", media._encode(rendered, "JPEG"))
    chart = preview_samples.chart("R8304")
    rows = _records(chart)
    rows[0].update(median=912.3, minimum=912.3, maximum=912.3)
    packet = b"tEXtRecords\0" + json.dumps(rows).encode()
    prefix = chart[:chart.index(b"tEXtRecords\0") - 4]
    forged = prefix + (len(packet) - 4).to_bytes(4) + packet + zlib.crc32(packet).to_bytes(4) + chart[-12:]
    return {"faint.pdf": faint, "blank.pdf": media._pdf("q Q"), "native.png": chart, "conflict.png": forged}


def _watch(client, batch_id: str, info: dict, db: Path, samples: set[str]):
    levels = info["levels"]
    selected = stages.mixed(levels)
    changed = {}
    deadline = time.monotonic() + 1800
    notice = poll = 0
    idle_since = reported = None
    while time.monotonic() < deadline:
        current = status(client)
        progress = current["visionProgress"]
        assert not progress["unreleased"] and current["visionStatus"] != "unavailable"
        if len(levels) > 1:
            for row in progress.get("requests", ()):
                stage = row["stage"]
                if stage not in selected or stage in changed or not row.get("input"):
                    continue
                if stage == "validity" and row["streaming"]:
                    continue
                if stage != "validity" and not (row["accepted"] and row["streaming"]):
                    continue
                assert row["effort"] == selected[stage]
                next_level = levels[0] if row["effort"] == levels[-1] else levels[-1]
                changed[stage] = dict(wave=progress["wave"], new=next_level, **row)
                selected[stage] = next_level
                show({"switch": stage, "observed": changed[stage]})
                info = cases._save(client, info, selected)
                break
        if time.monotonic() >= poll:
            snapshot = _status(client)
            batch, = [b for b in snapshot["batches"] if b["id"] == batch_id]
            assert batch["status"] in ("open", "completed")
            assert not any(j.get("summaryWait") or j["status"] == "failed" for j in snapshot["jobs"])
            preview = current["publicPreview"]
            if (batch["status"] == "completed" and current["revision"] == snapshot["revision"]
                    and not current["running"] and not progress["active"] and not preview["unavailable"]
                    and current["visionStatus"] == "ready"):
                details = materials_visuals.review_state(db, current["revision"], samples)
                if details != reported:
                    show({"reviewEligibility": details, "previews": preview, "switchesObserved": sorted(changed)})
                    reported = details
                rows = details.get("baseline.png", [])
                approved = (len(rows) == 1 and rows[0]["public"] and rows[0]["records"] == rows[0]["originals"] == 2)
                if not preview["pending"] and not preview["retry"] and preview["allowed"] and approved:
                    anchor, = [e for e in snapshot["entries"] if e["name"] == "baseline.png"]
                    return selected, changed, evidence.position_digest([anchor["id"], 0, 0])
                if not preview["pending"]:
                    idle_since = idle_since or time.monotonic()
                    if time.monotonic() - idle_since >= 20:
                        raise AssertionError("基准图未获得完整原生记录和独立审图许可，见 reviewEligibility")
                else:
                    idle_since = None
            else:
                idle_since = None
            if time.monotonic() >= notice:
                show({"switchesObserved": sorted(changed), "batch": batch["status"], "previews": preview})
                notice = time.monotonic() + 30
            poll = time.monotonic() + 1
        time.sleep(.02 if "validity" not in changed and len(levels) > 1 else .1)
    raise TimeoutError("等待四阶段切换和最终审核超时")


def _lane(logs: Path, old: dict, library: str):
    identity = tuple(old[k] for k in ("wave", "request", "slot"))
    policy, renewed, confirmed = [], {}, set()
    sent = False
    for path in logs.glob("supervisor.log*"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "materials-vision-policy event=" in line:
                fields = dict(re.findall(r"\b(\w+)=(\S+)", line))
                if tuple(int(fields[k]) for k in ("wave", "request", "slot")) == identity:
                    policy.append(fields)
            elif event := evidence._OUT.search(line):
                _, purpose, level, stamp, wave, request, slot, _ = event.groups()
                key = tuple(map(int, (wave, request, slot)))
                if purpose != old["purpose"]:
                    continue
                extra = evidence._metadata(line[event.end():], purpose, library)
                if key == identity:
                    assert all(extra[k] == old[k] for k in ("input", "position", "execution", "revision", "stage"))
                    assert old["generation"] == int(extra["generation"]) and old["effort"] == level
                    sent = True
                elif extra["position"] == old["position"] and int(extra["generation"]) > old["generation"]:
                    assert extra["execution"] != old["execution"] and level == old["new"]
                    renewed[key] = int(stamp)
            elif event := evidence._DONE.search(line):
                _, purpose, *key = event.groups()
                if purpose == old["purpose"]:
                    confirmed.add(tuple(map(int, key)))
    assert sent, "原请求未实际发出"
    invalid, = [v for v in policy if v["event"] == "invalidated"]
    final, = [v for v in policy if v["event"] == "discarded"]
    assert invalid["policyChanged"] == invalid["submitted"] == final["resultDiscarded"] == "1"
    assert final["hardCancel"] == final["foreground"] == final["queueChanged"] == "0"
    trace = [e for e in materials_latency._vision_events(logs.parent, logs.name)
             if (e.wave, e.request, e.slot) == identity and e.purpose == old["purpose"]]
    stamp = int(invalid["eventNs"])
    assert any(t.kind == "streaming" and t.stamp <= stamp for t in trace) == old["streaming"]
    kinds = [t.kind for t in trace]
    assert kinds[0] == "dispatch" and "unreleased" not in kinds
    assert kinds[-2:] == ["cancel", "released"] or kinds[-1] == "complete" and final["normalTerminal"] == "1"
    assert int(final["deadlineNs"]) >= trace[-1].stamp >= stamp
    replacements = [k for k in confirmed if k in renewed and renewed[k] > int(final["eventNs"])]
    assert replacements, "原位置未按新档重发并完整结束"
    show({"stage": old["stage"], "discarded": identity, "completed": sorted(replacements),
          "phase": "streaming" if old["streaming"] else "submitted", "normalTerminal": final["normalTerminal"] == "1",
          "invalidatedToDrainMs": (trace[-1].stamp - stamp) / 1e6})


def _copies(client, db, files):
    current = _status(client)
    entries = {e["name"]: e for e in current["entries"] if e["name"] in files}
    assert entries.keys() == files.keys()
    snapshot = database.snapshot(db)
    assert snapshot.head.revision == current["revision"]
    for name, entry in entries.items():
        item = client.get(_BASE + "entry", params={"id": entry["id"]}).raise_for_status().json()["entry"]
        assert item["digest"] == sha256(files[name]).hexdigest()
        if name == "blank.pdf":
            assert item["state"] == "skipped" and not item["fragments"] and not item["overview"]
            skip, = item["skipDetails"]
            assert skip == dict(reason="empty", location="PDF 第 1 页", attempts=1)
            assert item["id"] not in snapshot.knowledge
            show({"blankPage": "empty", "attempts": 1})
            continue
        assert item["state"] == "ready" and not item.get("skipped") and not item.get("skipDetails"), "有效原件存在误跳"
        part, = item["fragments"]
        assert part["summary"].strip() and part["actualByStage"]
        if name == "faint.pdf":
            assert part["visual"] and not part["text"] and part["location"] == "PDF 第 1 页"
            show({"faintScan": "read", "confirmed": bool(part.get("confirmReason")),
                  "actualByStage": part["actualByStage"]})
        if name in ("native.png", "conflict.png"):
            originals = _records(files[name])
            assert part["records"] == originals
            view, = snapshot.knowledge[item["id"]]["fragments"]
            allowed = materials_visuals.record_positions(view, originals)
            show({"sample": name, "authorizedPositions": allowed})
            if name == "native.png":
                assert allowed == [0, 1]
            else:
                assert 0 not in allowed and "912.3" not in json.dumps(view)


async def _query(gateway, model, head, samples):
    async with customer_stack.connect(gateway, model) as chat:
        case = preview_samples.cases()[0]
        assert await preview_protocol.check(chat.session, case, samples, head)
        reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": case.query.replace("R8301", "R8304")})
        assert not reply.isError and reply.structuredContent
        assert "912.3" not in reply.model_dump_json(by_alias=True)
        lines = [line for row in reply.structuredContent["results"] for line in row["content"].splitlines()]
        preview_protocol._measurements(lines, "R8304", case.values)


def run(client, gateway, db: Path, args, key):
    assert not args.hybrid and not _status(client)["entries"]
    info = cases._matrix(client, cases._verify(client, gateway, db, args.model, key, "auto"))
    normal = media.samples()
    files = {k: normal[k] for k in ("scan.pdf", "manual.pdf", "note.txt")}
    files["baseline.png"] = preview_samples.chart("R8301")
    start = time.monotonic_ns()
    selected, changed, anchor = _watch(client, cases._submit(client, files), info, db, set(files))
    cases._verify(client, gateway, db, args.model, key, selected)
    _, runtime = _runtime(db, gateway)
    logs = db.parents[2] / "state/logs" / runtime["runId"]
    head = database.head(db)
    evidence.outbound(logs, args.model, stages.outbound(info["levels"], selected), start,
                      {"validity", "understand", "verify", "align", "public_review"}, library=head.uuid,
                      proofs=evidence.approvals(db, set(files)), prior=changed, public_position=anchor)
    for row in changed.values():
        _lane(logs, row, head.uuid)
    _copies(client, db, files)
    if info["levels"]:
        selected["understand"] = info["levels"][0]
        cases._save(client, info, selected)
    extra = _scans()
    since = time.monotonic_ns()
    cases._batch(client, cases._submit(client, extra, mode="append"), "completed")
    _copies(client, db, extra)
    cases._verify(client, gateway, db, args.model, key, selected, since=since,
                  required={"validity", "verify", "align"}, proofs=evidence.approvals(db, set(extra)))
    asyncio.run(_query(gateway, args.model, database.head(db), files))
    switchable = len(info["levels"]) > 1
    if switchable:
        assert changed.keys() == stages.FIELDS.keys(), "未捕获所有四轮实际切档"
    show({"model": args.model, "nativeLevels": len(info["levels"]), "switchable": switchable,
          "switched": sorted(changed), "validPositionsSkipped": 0, "conflictingValueLeaked": False})
