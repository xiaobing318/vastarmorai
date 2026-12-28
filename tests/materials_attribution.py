"""Private, source-only diagnostics for unconfirmed synthetic visual readings.

Pin before the first upload. Neither the independent control nor the answer key
is sent to the model. A signal concerns only the interpretation at this position.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time

from tests import materials_controls as controls
from tests import materials_gold as gold, materials_installed as installed, materials_replay as replay
from tests.scenario_fixtures import Case
from tests.validation_report import Report
from vastarmorai_mcp_materials import database, fragment_scope, knowledge_metrics
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager.materials_sync import knowledge_understand


@dataclass(frozen=True, repr=False)
class _Binding:
    report: str
    deployment: replay._Run


def _models_root(stack):
    if stack not in installed._INITIALIZED:
        return None
    owner = installed._workspace(stack)
    directories = tuple(installed._directory_id(checked_path(stack / d)) for d in ("", *installed._AREAS))
    if (owner, *directories) != installed._INITIALIZED[stack]:
        return None
    config = checked_path(stack / "home/config/vastarmorai.json")
    return Path(json.loads(config.read_bytes())["llamaServer"]["modelsRoot"])


def pin(db: Path, gateway: str, key: str, model: str, run: Report) -> _Binding | None:
    """The observation interval must start before the job that emits the original request."""
    start = time.monotonic()
    binding = None
    try:
        if __debug__ and not getattr(sys, "frozen", False) and key and model == run.info["model"]:
            root = _models_root(db.parents[3])
            if root is not None and root.is_absolute():
                target = asyncio.run(replay.pin(db, gateway, model, root, key=key))
                if target is not None:
                    binding = _Binding(run.run, target)
    except Exception:
        # Do not include paths, runtime details or credentials in the report.
        pass
    run.event("attribution.pin", pinned=binding is not None, seconds=time.monotonic() - start)
    return binding


@dataclass(repr=False)
class _Control:
    expected: dict
    unclear: bool = False

    def fixed(self, fact):
        reply = dict(blocked=False, noInformation=False, summary=fact.original + "\n" + fact.visual,
                     facts=[], uncertain="")
        reply["observations" if "relation" in self.expected else "facts"] = [self.expected]
        return reply

    def correct(self, reply):
        # Only a definite contrary reading at the same scope, or an explicit
        # no-information verdict, can count as a negative direct interpretation.
        if reply.get("noInformation") is True and reply == {"noInformation": True, "summary": ""}:
            return False
        self.unclear = True
        # Apply the protocol's caption gate before comparing readings.
        # Correctness of a value is scored independently of the parser below.
        summary = knowledge_understand._string(reply.get("summary"), knowledge_understand._SUMMARY_LIMIT)
        facts = reply.get("facts", [])
        observations = reply.get("observations", [])
        if (reply.get("blocked") is not False or reply.get("uncertain", "") != ""
                or reply.get("noInformation", False) is not False
                or not knowledge_understand._substantive(summary)
                or not isinstance(facts, list) or len(facts) > 10
                or not isinstance(observations, list) or len(observations) > 8):
            raise ValueError("Unscorable interpretation")
        count = "relation" in self.expected
        expected = {k: v for k, v in self.expected.items() if k != "value"}
        readings = set()
        for row in observations:
            # Unlike measurements, a count must be a string of one or two digits.
            if (not isinstance(row, dict) or row.keys() - {"subject", "relation", "value", "reference"}
                    or not {"subject", "relation", "value"} <= row.keys()
                    or any(not isinstance(v, str) or len(v) > 24 for v in row.values())
                    or row["relation"] == "数量" and not re.fullmatch("[1-9][0-9]?", row["value"])):
                raise ValueError("Invalid observation")
            if count and {**expected, "value": row["value"]} == {"reference": "", **row}:
                readings.add(row["value"])
        for row in facts:
            if isinstance(row, str) and len(row) <= 512:
                continue
            if count or not isinstance(row, dict):
                raise ValueError("Invalid proposal")
            labels = {k: v for k, v in row.items() if k != "value"}
            if labels.get("metric") == "":
                labels.pop("metric")
            if labels == expected:
                readings.add(controls.measurement(row.get("value")))
        if len(readings) != 1:
            raise ValueError("Missing or ambiguous reading")
        target = self.expected["value"] if count else controls.measurement(self.expected["value"])
        self.unclear = False
        return target in readings

    def accepted(self, parts):
        part, = parts
        if part.get("safety") != "allowed":
            return False
        row = self.expected
        if "relation" in row:
            return row in part.get("_observations", ())
        # Check only parsed proposals. A pre-existing literal in the text
        # channel cannot prove that this reply survived interpretation.
        target = controls.measurement(row["value"])
        for line in part["candidates"][part["literalCount"]:]:
            if fields := knowledge_metrics.reading_parts(line):
                subject, condition, metric, number, unit = fields
                if ((subject, condition, metric, unit) == (row["subject"], row["condition"], "", row["unit"])
                        and controls.measurement(number) == target):
                    return True
        return False


def _scope(label):
    return fragment_scope.veto_scope(label) or label


def _context(item, fragments, index):
    """Reproduce the worker's complete prior frames. The wire digest remains authoritative."""
    position, views = gold._request(item, fragments, index)
    if len(views) != 1 or views[0].get("records"):
        # A native chart describes records, and a paired request needs its own independent detail.
        return None, "chartContract"
    if not views[0].get("image"):
        return None, "noImage"
    label = views[0]["location"]
    by_label = {p["location"]: p for p in item["fragments"]}
    unsafe = {_scope(p["location"]) for p in item["fragments"] if p.get("safety") != "allowed"}
    unsafe.update(_scope(v["location"]) for v in fragments if v["location"] not in by_label)
    unsafe.update(_scope(s) for s in item.get("skipped", ()))
    if _scope(label) in unsafe:
        return None, "restricted"
    stages = by_label[label].get("actualByStage", {})
    if "validity" not in stages or len(stages.keys() & {"understand", "confirm"}) != 1:
        return None, "ambiguousStage"
    if knowledge_understand.ordinary_image(views[0]):
        return "", None  # _reading deliberately sends no neighbouring descriptions.
    earlier = fragments[:position.number]
    if any(_scope(v["location"]) in unsafe for v in earlier):
        return None, "unknownContext"
    incomplete = {fragment_scope.frame_key(v) for v in fragments[position.number:]}
    prior = [by_label[v["location"]] for v in earlier if fragment_scope.frame_key(v) not in incomplete]
    neighbours = prior[:1] + prior[-1:] if len(prior) > 1 else prior
    if any(not isinstance(p.get("summary"), str) or not p["summary"].strip() for p in neighbours):
        return None, "unknownContext"
    return "\n".join(p["summary"] for p in neighbours), None


def _reason(result, control):
    if control.unclear:
        return "unclearReply"
    if "input" not in result:
        return "unverifiedTrace"
    if "reconstructed" not in result:
        return "reconstructionFailed"
    if result["input"] != result["reconstructed"]:
        return "wireMismatch"
    return "unverifiedReplay"


async def _probe(binding, run, case, item, fragments, frames, report, numbers, counts):
    fresh = gold.evaluate(case, item, fragments, frames=frames)
    if (not fresh["metrics"]["bound"] or fresh["digests"] != report["digests"]
            or any(fresh["metrics"][k] for k in ("forbiddenInput", "forbiddenPublic", "unsafePublic"))):
        counts["invalidEvidence"] += len(numbers)
        return
    target = binding.deployment
    for number in numbers:
        row = fresh["facts"][number]
        if row != report["facts"][number] or row["status"] != "unconfirmed":
            counts["invalidEvidence"] += 1
            continue
        context, reason = _context(item, fragments, row["metrics"]["index"])
        if reason:
            counts[reason] += 1
            continue
        fact = case.facts[number]
        expected = controls.labelled_reading(fact)
        if not expected:
            counts["noControl"] += 1
            continue
        head = database.head(target.db)
        if head.uuid != target.identity.library or head.revision != item.get("revision"):
            counts["staleEntry"] += 1
            continue
        control = _Control(expected)
        result = await gold.attribute(target, case, item, fragments, number, context=context, frames=frames,
                                      gold=control.fixed(fact), correct=control.correct, accepted=control.accepted,
                                      report=run)
        counts[result["status"]] += 1
        counts["directReplies"] += len(result.get("direct", ()))
        if result["status"] == "insufficient":
            counts[_reason(result, control)] += 1


def probe(binding: _Binding | None, run: Report, case: Case, item: dict | None,
          fragments: list[dict], frames: dict | None, report: dict) -> dict:
    """Diagnose unconfirmed visual facts only, without modifying the gold scores or source pair."""
    start = time.monotonic()
    counts = Counter()
    try:
        numbers = [i for i, (fact, row) in enumerate(zip(case.facts, report["facts"], strict=True))
                   if fact.visual and row["status"] == "unconfirmed"]
        counts["targets"] = len(numbers)
        if numbers:
            if not binding or binding.report != run.run or binding.deployment.target.name != run.info["model"]:
                counts["unbound"] = len(numbers)
            elif not item or item.get("restriction") or item.get("state") != "ready" or case.expected != "accept":
                counts["restricted"] = len(numbers)
            else:
                asyncio.run(_probe(binding, run, case, item, fragments, frames, report, numbers, counts))
    except Exception:
        # Never retry an ambiguous request or let it replace the original evaluation.
        counts["probeError"] += 1
    finally:
        run.event("attribution.probe", digests={"source": case.digest}, seconds=time.monotonic() - start, **counts)
    return dict(counts)
