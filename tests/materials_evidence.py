"""Read only redacted events and the synthetic private profile in a live acceptance run."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from tests import customer_stack, materials_stages as stages, preview_protocol, preview_samples
from tests.materials_live import show
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import preview_policy
from vastarmorai_service_manager.materials_sync.knowledge_intake import _queue


_OUT = re.compile(r"materials-vision outbound model=(\S+) purpose=(\S+) reasoning=(\S+) "
                  r"monotonic_ns=(\d+) wave=(\d+) request=(\d+) slot=(\d+) field=(\w+)")
_DONE = re.compile(r"materials-vision complete monotonic_ns=(\d+) purpose=(\S+) "
                   r"wave=(\d+) request=(\d+) slot=(\d+)")
_DIGEST = re.compile("[0-9a-f]{64}")


def _metadata(suffix: str, purpose: str, library: str) -> dict:
    extra = dict(re.findall(r"\b(\w+)=(\S+)", suffix))
    assert extra.get("stage") == stages.stage(purpose), "实际审核阶段不符"
    assert all(_DIGEST.fullmatch(extra.get(k, "")) for k in ("input", "execution", "position")), "实发摘要缺失"
    assert re.fullmatch(r"\d+", extra.get("generation", "")), "策略代次缺失"
    revision = extra.get("revision", "")
    assert re.fullmatch(r"[a-f0-9]{32}:\d+:\d+", revision) and revision.partition(":")[0] == library, "资料库归属不符"
    keys = ("stage", "generation", "revision", "input", "execution", "position")
    if extra.get("calibration"):
        assert _DIGEST.fullmatch(extra["calibration"])
        keys += ("calibration",)
    return {k: extra[k] for k in keys}


def approvals(db: Path, names: set[str], *, official=False) -> list[dict]:
    groups = {"manual": []}
    if official:
        groups["official"] = []
    with database.reader(db) as conn:
        head = database.read_head(conn)
        for source, in conn.execute("SELECT source FROM documents WHERE version=? AND restriction=''", (head.active,)):
            doc = json.loads(source)
            entry = doc.get("knowledge")
            if entry and entry["name"] in names:
                destination = groups["manual"]
            elif official and (entry := doc.get("understanding")):
                destination = groups["official"]
            else:
                continue
            for part in entry["fragments"]:
                for proof in part.get("proofs", ()):
                    if proof["decision"] == "supported" and not proof.get("manual"):
                        assert proof["location"] == part["location"]
                        assert proof["effort"] == part["actualByStage"]["verify"]
                        destination.append(dict(proof, sourcePosition=part.get("inputDigest"),
                                                actualByStage=part["actualByStage"]))
    assert all(groups.values()), "缺少本轮已获复核支持的凭据"
    show({"supportedProofs": {k: len(v) for k, v in groups.items()}})
    return [proof for rows in groups.values() for proof in rows]


def position_digest(origin) -> str:
    location = json.dumps(origin, ensure_ascii=False, sort_keys=True).encode()
    return sha256(len(location).to_bytes(8) + location).hexdigest()


def _link(proof: dict, events: set[tuple]) -> None:
    position = position_digest(proof.get("sourcePosition") or [proof["origin"], proof["location"]])
    level = proof["effort"] or "webui-max"
    assert proof["stage"] == "verify"
    assert ("align", position, proof["input"], level, proof["execution"]) in events, "无法对应成功的原件复核实发"
    if proof.get("blindInput"):
        assert any(e[:4] == ("verify", position, proof["blindInput"], level) for e in events), "无法对应成功的原件盲读"
    if proof.get("sourcePosition"):
        levels = proof["actualByStage"]
        assert "validity" in levels and levels.keys() & {"understand", "confirm"}
        for purpose in levels.keys() & {"validity", "understand", "confirm"}:
            assert any(e[0] == purpose and e[1] == position and e[3] == (levels[purpose] or "webui-max")
                       for e in events), "同一位置缺少按记录档位完成的前序请求"


def outbound(logs: Path, model: str, expected: str | dict, start: int, required: set[str], *,
             library: str = "", proofs=(), prior=None, public_position=None) -> list[str]:
    """Run-specific directory and monotonic request times survive log rotation."""
    requests, completed = {}, {}
    for log in logs.glob("supervisor.log*"):
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if event := _DONE.search(line):
                    stamp, purpose, *identity = event.groups()
                    if int(stamp) < start:
                        continue
                    assert tuple(identity) not in completed, "重复的后台完成记录"
                    completed[tuple(identity)] = (int(stamp), purpose)
                elif event := _OUT.search(line):
                    name, purpose, level, stamp, wave, request, slot, field = event.groups()
                    if int(stamp) < start:
                        continue
                    stage = stages.stage(purpose)
                    budget = expected[stage] if isinstance(expected, dict) else expected
                    metadata = _metadata(line[event.end():], purpose, library) if library else {}
                    if prior and stage in prior and int(metadata["generation"]) == prior[stage]["generation"]:
                        budget = prior[stage]["effort"]
                    assert name == model and level == budget, (name, purpose, level, budget)
                    assert field == ("omitted" if budget == "webui-max" else "present")
                    identity = (wave, request, slot)
                    assert identity not in requests, "同槽重复实发"
                    requests[identity] = (int(stamp), purpose, level, field, metadata)
    matched, events = set(), set()
    metrics = {}
    for identity, (stamp, purpose, level, field, metadata) in sorted(requests.items(), key=lambda pair: pair[1][0]):
        ended, reported = completed.get(identity, (0, None))
        record = metrics.setdefault(purpose, dict(sent=0, completed=0, elapsedMs=0))
        record["sent"] += 1
        if reported is not None:
            assert ended >= stamp and reported == purpose, "实发与完成记录不匹配"
            matched.add(purpose)
            record["completed"] += 1
            record["elapsedMs"] += round((ended - stamp) / 1e6)
            if library:
                events.add((purpose, metadata["position"], metadata["input"], level, metadata["execution"]))
        if library:
            wave, request, slot = map(int, identity)
            show({"run": logs.name, "wave": wave, "request": request, "slot": slot, "purpose": purpose,
                  "level": level, "field": field, "sentNs": stamp, "completedNs": ended or None, **metadata})
    if library:
        show({"run": logs.name, "byPurpose": metrics})
    for proof in proofs:
        _link(proof, events)
    if public_position:
        assert any(event[:2] == ("public_review", public_position) for event in events), "指定公开图片缺少审图完成记录"
    assert required <= matched, f"当前阶段缺少成功实发证据 {sorted(required - matched)}"
    return sorted(matched)


def private(db: Path, head, path: str) -> tuple[str, set[str], int]:
    """Short read-only snapshot. No model outputs, credentials or opaque references are logged."""
    uri = _queue(db, head.uuid).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        attempts = 0
        if conn.execute("SELECT 1 FROM sqlite_schema WHERE name='official_failures'").fetchone():
            row = conn.execute("SELECT attempts FROM official_failures WHERE path=?", (path,)).fetchone()
            attempts = row[0] if row else 0
        generation = preview_policy.read(conn).generation
        vetoes = {r[0] for r in conn.execute("SELECT key FROM preview_revocations")}
        return generation, vetoes, attempts


async def preview(gateway, model, head, files, previous=None, *, held=False) -> str:
    """Fetch a real public resource and verify that private images have no public reference."""
    positive, _, negative, *_ = preview_samples.cases()
    async with customer_stack.connect(gateway, model) as chat:
        if previous:
            await preview_protocol.unavailable(chat.session, previous)
        item = await preview_protocol.check(chat.session, positive, files, head)
        assert item and item["ref"] != previous, "未签发新的公开画面引用"
        assert await preview_protocol.check(chat.session, negative, files, head, held=held) is None
        show({"publicImage": "verified", "privateImage": "held" if held else "answerable-with-veto",
              "oldReferenceRejected": bool(previous)})
        return item["ref"]


def check_review(previous, current, stats: dict, *, held=False) -> None:
    if stats["unavailable"] or stats["retry"] or stats["pending"] or not stats["allowed"]:
        raise AssertionError("公开预览尚未完成或缺少允许样例，不能认定重审通过")
    generation, vetoes, _ = current
    assert generation and stats["denied"] and (held or vetoes), "缺少受限画面或持久否决"
    if previous:
        assert previous[0] != generation, "调档后的审核代次未更新"
        assert previous[1] <= vetoes, "原有否决记录已丢失"


def drain_diagnostics(logs: Path) -> None:
    """Keep only timing and lane identity metadata from this run on a failed interruption."""
    pattern = re.compile(r"materials-vision-drain event=(?:start|confirmed|failed|retry) stage=(?:cancel|slots|resident)"
                         r" error=[_A-Za-z]\w* wave=\d+ request=\d+ slot=\d+ submitted=\d signalled=\d accepted=\d"
                         r" identity=[a-z-]+ resident=[a-z-]+ quiet=\d+ remainingMs=-?\d+"
                         r"(?: trigger=[a-z-]+ purpose=\w+ streaming=\d signalNs=\d+ sampleNs=\d+ sampledNs=\d+"
                         r" samples=\d+ acceptedNs=\d+ cancelNs=\d+ lateBusy=\d lastQueue=[a-z]+"
                         r"(?: releaseReads=\d+ firstQuietNs=\d+ bothQuietNs=\d+)? eventNs=\d+)?")
    for path in logs.glob("supervisor.log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if event := pattern.search(line):
                    show({"drain": event[0]})
