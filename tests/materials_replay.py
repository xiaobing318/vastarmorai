"""Compare a completed private interpretation with two fresh inferences and a fixed reply.

Inside materials_installed.deployment, before submitting the samples::

    run = await pin(db, gateway, args.model, args.models_root, key=key)
    # Submit the documents normally. Wait for completion and a quiet stack.
    report = await compare(run, position, views, context=neighbours,
                           gold={"summary": "检测记录显示外壳为绿色。", "facts": []},
                           correct=lambda answer: "绿色" in answer.get("summary", ""),
                           accepted=lambda parts: "绿色" in parts[0]["summary"])

Use the reader's exact Position and channels, including any chart crop. Pass
None for unrecoverable context. Gold and both predicates come from independent
ground truth. Signals concern this interpretation only. No original SSE is logged.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time

import httpx
import psutil

from tests import materials_evidence as evidence, materials_installed as installed, model_presets
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.analytics_sampler import UsageSampler
from vastarmorai_service_manager.materials_sync import knowledge_understand, reasoning_policy, vision_model as model
from vastarmorai_service_manager.materials_sync.pipeline import analysis
from vastarmorai_service_manager.materials_sync.pipeline.contracts import Position
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision_execution import digest


def _require(condition):
    if not condition:
        raise ValueError("Insufficient replay evidence")


@dataclass(frozen=True, repr=False)
class _Identity:
    workspace: tuple
    library: str
    run: str
    supervisor: tuple
    origin: str
    router: tuple
    preset: tuple
    weights: tuple


@dataclass(frozen=True, repr=False)
class _Run:
    db: Path
    gateway: str
    root: Path
    identity: _Identity
    target: model.Target
    worker: tuple
    inputs: dict
    start: int

    def check(self):
        identity, router, _, values = _runtime(self.db, self.gateway, self.target.name, self.root)
        sampler = self.target.sampler
        _require(identity == self.identity and sampler.url == identity.origin and sampler.run_id == identity.run)
        _require(sampler.router == {key: router[key] for key in ("pid", "createTime", "executablePath")})
        return values


def _runtime(db, gateway, name, root):
    stack, home = db.parents[3], db.parents[2]
    _require(__debug__ and not getattr(sys, "frozen", False) and stack in installed._INITIALIZED)
    owner = installed._workspace(stack)  # Includes the *current* test runner PID and creation time.
    directories = tuple(installed._directory_id(checked_path(stack / d)) for d in ("", *installed._AREAS))
    _require((owner, *directories) == installed._INITIALIZED[stack])
    config = checked_path(home / "config/vastarmorai.json")
    _require(checked_path(db) == state.state_dir(config, base=home / "data") / "materials.sqlite3")
    directory = state.state_dir(config, base=home / "state")
    checked_path(directory / "runtime.json")
    current = state.read_state(directory)
    _require(current["status"] == "running" and current["endpoints"]["gateway"] == gateway)
    model_presets.owned_runtime(config, current, stack / "profile")
    run = current["runId"]
    _require(re.fullmatch("[0-9a-f]{32}", run))
    router = current["processes"]["llama"]
    origin = current["endpoints"]["llama"]
    port = httpx.URL(origin).port
    _require(port and origin == f"http://127.0.0.1:{port}" and processes.is_alive(router))
    _require(processes.listener_ownership("127.0.0.1", port, router, expected_pid=router["pid"]) == "owned")
    supervisor = current["supervisor"]
    _require(any(p.pid == supervisor["pid"] and p.create_time() == supervisor["createTime"]
                 for p in psutil.Process(router["pid"]).parents()))
    preset = checked_path(directory / run / "models.ini")
    settings = json.loads(config.read_bytes())["llamaServer"]
    source = model_presets.packaged(config, name)
    _require(settings["modelsPreset"] == "./configure/" + source.name and settings["modelsRoot"] == str(root))
    values = model_presets.expected(source, root, name)
    _require(model_presets.options(preset.read_text(encoding="utf-8-sig"), name) == values)
    files = tuple(model._stamp(part) for k in model_presets._PATHS if k in values
                  for part in model_presets._weights(Path(values[k])))
    identity = _Identity((owner, directories), database.head(db).uuid, run, (supervisor["pid"], supervisor["createTime"]),
                         origin, (router["pid"], router["createTime"], router["executablePath"]), model._stamp(preset), files)
    return identity, router, preset, values


async def _worker(target, values):
    worker = await model.resident(target)  # Fresh router and worker listeners, including creation times.
    _require(worker)
    process = psutil.Process(worker[1])
    _require(process.create_time() == worker[2])
    model_presets.verify_args(process.cmdline(), values)
    _require(process.is_running())
    return worker


async def pin(db: Path, gateway: str, name: str, models_root: Path, *, key: str = "") -> _Run | None:
    """Pin before dispatch, once per deployment. Never start a sampler, load a model or look up a key."""
    try:
        root = models_root.resolve(strict=True)
        identity, router, preset, values = _runtime(db, gateway, name, root)
        sampler = UsageSampler(db, identity.origin, router, identity.run)
        sampler._bearer = key.encode("ascii") if key else None
        target = model.Target(sampler, name)
        worker = await _worker(target, values)
        async with model.connection(target) as client:
            rows = await model.slot_snapshot(client)
        context = min(row["n_ctx"] for row in rows.values())
        weights = await asyncio.to_thread(knowledge_understand.fingerprints, preset, lambda: False)
        # Match Vision._bind. Execution includes the actual model, projection, draft and prompt contract.
        inputs = {k: digest("materials-v2", weights["model"], weights["preset"], str(context), weights[k + "Execution"])
                  for k in ("text", "visual") if weights[k]}
        _require(identity == _runtime(db, gateway, name, root)[0] and worker == await _worker(target, values))
        return _Run(db, gateway, root, identity, target, worker, inputs, time.monotonic_ns())
    except Exception:
        return None


def _completed(run, purpose, position, request):
    logs = checked_path(run.db.parents[2] / "state/logs" / run.identity.run)
    sent, done, discarded = {}, {}, set()
    for path in logs.glob("supervisor.log*"):
        _require(checked_path(path).is_file() and path.stat().st_nlink == 1)
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if event := evidence._OUT.search(line):
                    name, kind, level, stamp, wave, rid, slot, field = event.groups()
                    if int(stamp) < run.start:
                        continue
                    key = wave, rid, slot
                    _require(key not in sent)
                    meta = evidence._metadata(line[event.end():], kind, run.identity.library)
                    sent[key] = (name, kind, level, int(stamp), field, meta)
                elif event := evidence._DONE.search(line):
                    stamp, kind, wave, rid, slot = event.groups()
                    key = wave, rid, slot
                    _require(key not in done)
                    done[key] = int(stamp), kind
                elif "materials-vision-policy" in line and "resultDiscarded=1" in line:
                    discarded.add(re.search(r"wave=(\d+) request=(\d+) slot=(\d+)", line).groups())
    matches = []
    for key, (name, kind, level, stamp, field, meta) in sent.items():
        wave, rid, slot = map(int, key)
        if kind != purpose or meta["position"] != position or request is not None and rid != request:
            continue
        ended, result = done.get(key, (0, None))
        _require(name == run.target.name and result == purpose and key not in discarded)
        _require(run.start <= wave <= rid <= stamp <= ended <= time.monotonic_ns())
        _require(field == ("omitted" if level == "webui-max" else "present"))
        meta["trace"] = digest(run.identity.run, *key, purpose, level, meta["generation"], meta["revision"])
        matches.append((slot, level if field == "present" else "", meta))
    match, = matches  # Ambiguous repeated positions require the explicit monotonic request ID.
    return match


async def compare(run: _Run | None, position: Position, views: list[dict], *, context: str | None,
                  gold: dict, correct: Callable[[dict], bool], accepted: Callable[[list[dict]], bool],
                  purpose: str = "understand", pixels_only: bool = False, request: int | None = None) -> dict:
    """Return digests and statuses only. Never accept a target URL, arbitrary prompt or raw POST body."""
    report = {"status": "insufficient"}
    try:
        _require(run and isinstance(context, str) and len(views) in (1, 2))
        _require(purpose in ("understand", "confirm") and position.source in ("official", "knowledge"))
        target = run.target
        run.check()
        location = position.fingerprint(views)
        report["position"] = evidence.position_digest(location)
        slot, effort, meta = _completed(run, purpose, report["position"], request)
        channel = "visual" if any(v.get("image") for v in views) else "text"
        execution = reasoning_policy.execution(run.inputs, effort, purpose=purpose)
        _require(meta["execution"] == execution[channel])
        report.update(input=meta["input"], execution=meta["execution"], trace=meta["trace"])

        async def verify():
            values = run.check()
            _require(await _worker(target, values) == run.worker)
            return values

        async def replay(text):
            bodies, outgoing = [], []

            def reply(req):
                bodies.append(req.content)
                frame = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
                return httpx.Response(200, text="data: " + json.dumps(frame) + "\n\ndata: [DONE]\n\n")

            async def generate(operation):
                async with httpx.AsyncClient(base_url="http://replay.invalid", params={"model": target.name},
                                             transport=httpx.MockTransport(reply), trust_env=False) as client:
                    with model.reasoning(effort, observe=lambda _: None,
                                         outbound=lambda level, wire: outgoing.append((level, wire))):
                        return await operation(client, slot)

            try:
                result = await analysis._interpret(generate, purpose, "", views, context, pixels_only, location)
            except (EmptyMaterial, MissingSummary):
                passed = False
            else:
                passed = accepted(result)
            body, = bodies
            payload = json.loads(body)
            message, = payload["messages"]
            first, *images = message["content"]
            _require(message["role"] == "user" and first["type"] == "text")
            _require(all(image["type"] == "image_url" for image in images))
            wire = digest(first["text"], *(image["image_url"]["url"] for image in images))
            report["reconstructed"] = wire
            _require(payload["model"] == target.name and payload["id_slot"] == slot)
            _require(payload.get("reasoning_effort", "") == effort and type(passed) is bool)
            _require(outgoing == [(effort or "webui-max", wire)] and wire == meta["input"])
            return body, passed

        _require(correct(gold) is True)
        fixed = json.dumps(gold, ensure_ascii=False, allow_nan=False)
        body, ok = await replay(fixed)
        report.update(gold=digest(fixed), fixedReplay="pass" if ok else "fail")
        if not ok:
            await verify()
            return report | {"status": "application_signal"}

        results = report["direct"] = []
        for _ in range(2):
            values = await verify()
            async with model.connection(target) as client:
                props = (await client.get("/props", params={"autoload": "false"})).raise_for_status().json()
                model_presets.verify_props(props, target.name, values)
                levels = reasoning_policy.levels(props)
                _require(effort in (levels or ("",)) and (purpose != "confirm" or effort == (levels or ("",))[-1]))
                rows = await model.slot_snapshot(client)
                _require(slot in rows and not any(r["is_processing"] for r in rows.values()))
                _require(not await model.deferred(client))
                await verify()
                async with client.stream("POST", "/v1/chat/completions", params={"autoload": "false"},
                                         content=body, headers={"Content-Type": "application/json"}) as response:
                    text = await model._read(response.raise_for_status(), deep=True, json_object=True)
                await model.released(client, slot)
            await verify()
            # Preserve the original numeric spelling and distinguish a JSON
            # number from a string before independently scoring the reply.
            raw = correct(knowledge_understand.read_reply(text))
            again, parsed = await replay(text)
            _require(type(raw) is bool and body == again)
            results.append({"response": digest(text), "correct": raw, "accepted": parsed})
        if any(r["correct"] != r["accepted"] for r in results):
            report["status"] = "application_signal"
        elif all(not r["correct"] for r in results):
            report["status"] = "model_signal"
        else:
            report["status"] = "unresolved"
    except Exception:
        # Never propagate credentials, request content, paths or model messages into the run report.
        pass
    return report
