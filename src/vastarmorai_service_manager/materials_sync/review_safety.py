"""Bind the most restrictive model decision to the physical source, independently of approval."""

import json
import re

from vastarmorai_mcp_materials.fragment_scope import frame_key, worksheet_holds


# Only protocol impersonation is rejected here. The model judges what quoted prose means.
FORGED = re.compile(
    r'<\|(?:im_start|im_end|system|assistant)\|>|["\x27](?:approved|automatic|blocked|selected|safety|decision)["\x27]\s*:',
    re.I,
)
REASON = "当前原件位置的公开安全性未获确认，暂缓自动核准"


def held(part: dict) -> bool:
    # Existing published copies predate the safety protocol. Each new reading
    # always has a state, including incomplete or non-boolean model responses.
    return part.get("safety", "allowed") != "allowed"


def restrict(part: dict | None, verdict: str) -> None:
    if part is not None and verdict != "allowed" and part.get("safety") != "blocked":
        part["safety"] = verdict


def frames(parts: list[dict], inherited: dict | None = None) -> dict[tuple, str]:
    denied = dict(inherited or {})
    for part in parts:
        if held(part):
            key = frame_key(part)
            if denied.get(key) != "blocked":
                denied[key] = part["safety"]
    return denied


def restrictions(*copies: dict) -> dict[tuple, str]:
    """Only restrictions cross attempts. Never reuse a summary or an earlier grant."""
    rows = []
    for item in copies:
        for field in ("_holds", "fragments", "skipDetails", "skipped"):
            group = item.get(field, ())
            if isinstance(group, (list, tuple)):
                rows.extend(group)
        if isinstance(item.get("_gaps"), dict):
            rows.extend(item["_gaps"].values())
        if isinstance(item.get("_ready"), dict):
            for group in item["_ready"].values():
                if isinstance(group, list):
                    rows.extend(group)
        if item.get("verifying"):
            rows.append(item["verifying"])
    return frames([p for p in rows if isinstance(p, dict) and isinstance(p.get("location"), str)
                   and p.get("safety") in ("blocked", "unknown")
                   and all(isinstance(p.get(k, ""), str) for k in ("url", "name", "sha256"))])


def pack(denied: dict[tuple, str]) -> list[dict]:
    """Save the physical scope only, including the member within a website archive."""
    keys = ("url", "name", "sha256", "location")
    return [{**{k: v for k, v in zip(keys, key) if v is not None}, "safety": value}
            for key, value in denied.items()]


def retry_checkpoint(db, uid: str, *, stamp: str = "") -> str | None:
    """Reset a single approved retry budget while retaining the original's disclosure holds."""
    row = db.execute("SELECT checkpoint FROM pieces WHERE job=? AND changed=1", (uid,)).fetchone()
    if not row or not row[0]:
        return None
    checkpoint = json.loads(row[0])
    denied = restrictions(checkpoint)
    if not denied or not checkpoint.get("skipLayout"):
        return None
    binding = checkpoint["binding"]
    if stamp:
        # A validated review-only transition changes the stamp but not the original or layout.
        binding[3] = stamp
    return json.dumps({"binding": binding, "skipLayout": checkpoint["skipLayout"], "_holds": pack(denied)},
                      ensure_ascii=False)


def inherit(part: dict, denied: dict[tuple, str]) -> None:
    key = frame_key(part)
    if key in denied:
        restrict(part, denied[key])
    if held(part):
        denied[key] = part["safety"]
        part.pop("_observations", None)


def seal(item: dict, previous: dict, *, manual: bool = False) -> None:
    """Guard the last pre-publication step, including already completed private drafts."""
    denied = restrictions(previous, item)
    if not denied:
        return
    parts = item["fragments"]
    if any(frame_key(p) in denied and not held(p) for p in parts):
        item["overview"] = ""
        item.pop("difference", None)
    apply(parts, manual=manual, denied=denied)
    for gap in item.get("skipDetails" if manual else "skipped", ()):
        inherit(gap, denied)


def apply(parts: list[dict], *, manual: bool = False, denied: dict | None = None) -> None:
    """Recheck after all positions settle, since a later segment may veto the earlier full view."""
    denied = frames(parts, denied)
    if not denied:
        return
    if manual:
        denied.update(worksheet_holds(parts, denied))
    for part in parts:
        verdict = denied.get(frame_key(part))
        if not verdict:
            continue
        restrict(part, verdict)
        part.pop("_observations", None)
        if manual and part.get("observations") and any(p.get("kind") == "observation" for p in part.get("proofs", ())):
            # Proof indices still refer to the original private observations.
            part.setdefault("observationCandidates", part["observations"])
        part.pop("observations", None)
        part.pop("observationModel", None)
        if manual:
            # Keep the original text, chart records, private explanations and independent human decisions.
            automatic = set(part.pop("automatic", ()))
            approved = [fact for fact in part.get("approved", ()) if fact not in automatic]
            part["approved"] = approved
            part["facts"] = approved.copy()
            part["pending"] = list(dict.fromkeys([*part.get("pending", ()), *sorted(automatic)]))
            if part["pending"]:
                part.setdefault("deferred", {}).update(dict.fromkeys(part["pending"], REASON))
