"""Keep excluded text and unfinished picture reads tied to the original layout."""

from hashlib import sha256

from vastarmorai_mcp_materials import database

from .knowledge_files import iter_fragments
from .schema import encode
from .summary_policy import MAX_ATTEMPTS


def binding(item):
    # A pre-upgrade cursor could count pages whose only content was extracted locally.
    digest = item.get("digest")
    related = item.get("relatedDigests")
    if not digest and "data" in item:
        digest = sha256(item["data"]).hexdigest()
    # Existing entries bind the ordered attachment manifest through the pair stamp.
    if related is None and not item.get("expectedStamp") and item.get("related"):
        related = [{"name": key, "digest": sha256(value).hexdigest()} for key, value in item["related"].items()]
    return ["summary-v1", item.get("id") or item.get("name"), digest, item.get("expectedStamp"), related]


def layout_id(digest, assets, layout):
    return sha256(encode([digest, assets, layout]).encode()).hexdigest()


def _count(value):
    return type(value) is int and 1 <= value <= MAX_ATTEMPTS


def deferred_positions(draft):
    """Only gaps cross a retired automatic job. Never carry text, facts, approvals or responses."""
    if not draft.get("skipLayout"):
        return None
    if draft.get("layout"):
        # The draft can be paused between attempts, after the gap has left "missing".
        counts = draft.get("attempts", {})
        reasons = draft.get("reasons", {})
        skipped = list(draft.get("empty", ()))
        for label in counts:
            if label not in draft.get("empty", {}) and label not in draft.get("unavailable", {}):
                skipped.append(label)
        details = [{"location": label, "reason": reasons.get(label, "missing"), "attempts": counts[label]}
                   for label in skipped if label in counts]
    else:
        skipped = draft.get("skipped", [])
        details = [{k: d[k] for k in ("location", "reason", "attempts")} for d in draft.get("skipDetails", ())]
    if skipped or draft.get("textOnly") or draft.get("imageAttempts"):
        return {"skipLayout": draft["skipLayout"], "skipped": skipped, "skipDetails": details,
                "textOnly": draft.get("textOnly", {}), "imageAttempts": draft.get("imageAttempts", {})}
    # A completed position no longer owns the failures from a previous attempt.
    return {}


def read_locations(draft):
    visited = {p["location"] for p in draft["fragments"]}
    if part := draft.get("verifying"):
        visited.add(part["location"])
    visited.update(p["location"] for p in draft.get("_paired", ()))
    return visited


def _combine_attempts(previous, current):
    # Distinct old pieces were read independently. Reclaims of a single
    # piece do not create another row. Never charge text requests to pixels.
    earlier = {d["location"]: d for d in previous["skipDetails"]}
    for label, count in current.get("textOnly", {}).items():
        old = earlier.get(label)
        if old and old["reason"] == "missing" and previous["imageAttempts"].get(label) == 0:
            current["textOnly"][label] = min(MAX_ATTEMPTS, old["attempts"] + count)
    for detail in current.get("skipDetails", ()):
        label = detail["location"]
        if detail["reason"] == "unsupported" and label in current["textOnly"]:
            detail["attempts"] = current["textOnly"][label]
        old = earlier.get(label)
        if not old or detail["reason"] not in ("missing", "empty"):
            continue
        if old["reason"] == "empty":
            detail.update(old)
            current["imageAttempts"].pop(label, None)
        elif (old["reason"] == "missing"
              and (label in current["textOnly"]) == (label in previous["textOnly"])
              and (current["imageAttempts"].get(label) == 0) == (previous["imageAttempts"].get(label) == 0)):
            count = min(MAX_ATTEMPTS, old["attempts"] + detail["attempts"])
            detail["attempts"] = count
            if current["imageAttempts"].get(label):
                if count == MAX_ATTEMPTS:
                    del current["imageAttempts"][label]
                else:
                    current["imageAttempts"][label] = count


def merge_positions(previous, draft):
    """An in-flight draft only supersedes positions it actually reached."""
    current = deferred_positions(draft)
    if not previous or previous["skipLayout"] != draft.get("skipLayout"):
        return current
    # A projectionless task may have finished all its text. It cannot reset
    # an earlier decision or an actual send for the corresponding pixels.
    unread = set(draft.get("unavailable", ()))
    unread.update(d["location"] for d in current.get("skipDetails", ()) if d["reason"] == "unsupported")
    if draft.get("projector") is False or (draft.get("state") == "partial" and not draft.get("model")):
        # A terminal text miss can omit the page from both fragments and
        # unsupported. Its absence is not a third send of an earlier picture.
        unread.update(k for k, count in previous["imageAttempts"].items() if count)
        visual = (p["location"] for p in draft.get("layout") or draft.get("fragments", ()) if p.get("visual"))
        unread.update(k for k in visual if previous["imageAttempts"].get(k) != 0)
    keep = unread & (set(previous["skipped"]) | previous["imageAttempts"].keys())
    # Zero identifies a text-only miss. The later text verdict closes that
    # input while the image still has its entire independent budget.
    keep.difference_update(k for k in current.get("textOnly", ()) if previous["imageAttempts"].get(k) == 0)
    if keep and current:
        current["skipped"] = [k for k in current["skipped"] if k not in keep]
        current["skipDetails"] = [d for d in current["skipDetails"] if d["location"] not in keep]
        current["imageAttempts"] = {k: v for k, v in current["imageAttempts"].items() if k not in keep}
    _combine_attempts(previous, current)
    visited = read_locations(draft)
    for field in ("skipped", "textOnly", "imageAttempts"):
        visited.update(current.get(field, ()))
    visited.difference_update(keep)
    skipped = [label for label in previous["skipped"] if label not in visited]
    details = [d for d in previous["skipDetails"] if d["location"] not in visited]
    result = {"skipLayout": previous["skipLayout"], "skipped": [*current.get("skipped", ()), *skipped],
              "skipDetails": [*current.get("skipDetails", ()), *details]}
    for field in ("textOnly", "imageAttempts"):
        result[field] = {**current.get(field, {}), **{k: v for k, v in previous[field].items() if k not in visited}}
    if result["skipped"] or result["textOnly"] or result["imageAttempts"]:
        return result
    return {}


def reconcile_completed(draft, gaps):
    """Adjust accounting on closed drafts without re-reading unaffected pages."""
    current = deferred_positions(draft)
    if current == (gaps or {}):
        return True
    if (not gaps or draft.get("layout") or draft.get("state") not in ("ready", "partial")
            or draft.get("skipLayout") != gaps["skipLayout"]):
        return False
    partial = draft["state"] == "partial" and not draft["model"]
    labels = set(gaps["skipped"])
    details = {d["location"]: d for d in gaps["skipDetails"]}
    present = set(draft["skipped"])
    if details.keys() != labels or not present <= labels or len(draft.get("skipDetails", ())) != len(present):
        return False
    # A text-only response can coexist with an outstanding image count.
    # No accepted text or input proof is changed by restoring this counter.
    if labels != present:
        captions = {p["location"] for p in draft["fragments"] if p.get("visual")
                    and p.get("channels", {}).get("image") is False and p["channels"].get("text")}
        if not partial or any(k not in captions or details[k]["reason"] != "missing"
                              or not gaps["imageAttempts"].get(k) or k in gaps["textOnly"] for k in labels - present):
            return False
    for field in ("textOnly", "imageAttempts"):
        values = draft.get(field, {})
        if any(values.get(k) != gaps[field].get(k) for k in (values.keys() | gaps[field].keys()) - labels):
            return False
    adjusted = []
    for old in draft.get("skipDetails", ()):
        label = old["location"]
        new = details.get(label)
        if not new or (old["reason"] != new["reason"] and not (
                partial and old["reason"] in ("unsupported", "missing"))):
            return False
        reason = new["reason"]
        if reason == "missing" and new["attempts"] < MAX_ATTEMPTS:
            if not partial or not gaps["imageAttempts"].get(label):
                return False
            reason = "unsupported"
        adjusted.append({**old, "reason": reason, "attempts": new["attempts"]})
    draft["skipDetails"] = adjusted
    for field in ("textOnly", "imageAttempts"):
        if gaps[field]:
            draft[field] = gaps[field]
        else:
            draft.pop(field, None)
    return True


def restore(checkpoint, source, text):
    """A positive unsupported count alone is not a verdict about the text layer."""
    visual = {p["location"]: p for p in checkpoint["layout"] if p["visual"]}
    text_only = checkpoint["textOnly"] = {}
    images = checkpoint["imageAttempts"] = {}
    if source.get("skipLayout") != checkpoint["skipLayout"]:
        return
    if not isinstance(source.get("textOnly", {}), dict) or not isinstance(source.get("imageAttempts", {}), dict):
        raise ValueError("待补画面的记录无效")
    for label, count in source.get("textOnly", {}).items():
        if label in visual and text[label].strip() and not visual[label]["records"] and _count(count):
            text_only[label] = count
    if "imageAttempts" not in source:
        # An old private missing response is direct evidence of a send. An
        # unsupported row alone never says whether any pixels were supplied.
        for label in source.get("missing", {}):
            count = source.get("attempts", {}).get(label)
            if (label in visual and (label in text_only or not text[label].strip())
                    and _count(count) and count < MAX_ATTEMPTS):
                images[label] = count
    for label, count in source.get("imageAttempts", {}).items():
        if label not in visual or type(count) is not int or not 0 <= count < MAX_ATTEMPTS:
            raise ValueError("待补画面的实次与位置不符")
        images[label] = count
        if count:
            checkpoint["attempts"][label] = count


def pixels(fragment):
    # In particular, a textless chart with records is never a text-only verdict.
    if not fragment or not fragment.get("image") or not fragment["text"].strip() or fragment["records"]:
        raise ValueError("待补画面已不匹配原件")
    return {**fragment, "text": ""}


def verified_pixels(item, part, fragment, data, related):
    """Reconstruct the same view only after verifying the pair, layout and actual image."""
    label = part["location"]
    entry = {k: v for k, v in item.items() if k not in ("revision", "version", "restriction")}
    assets = [{"name": k, "digest": sha256(v).hexdigest()} for k, v in related.items()]
    digest = sha256(data).hexdigest()
    if (entry.get("stamp") != database.pair_stamp(entry) or digest != entry.get("digest")
            or assets != entry.get("relatedDigests") or not _count(entry.get("textOnly", {}).get(label))
            or part["text"] or not part["visual"] or part.get("records")
            or not fragment["text"].strip() or fragment["records"]
            or not fragment["image"] or part.get("pixelDigest") != sha256(fragment["image"]).hexdigest()):
        raise ValueError("待核读的画面与副本不一致")
    layout = list(iter_fragments(item["name"], data, related, outline=True, outline_text=True))
    skipped = set(entry.get("skipped", ()))
    positions = [p["location"] for p in layout if p["location"] not in skipped]
    if (layout_id(digest, assets, layout) != entry.get("skipLayout")
            or positions != [p["location"] for p in entry["fragments"]]
            or not any(p["location"] == label and p["visual"] and not p["records"]
                       and p["text"] == fragment["text"] for p in layout)):
        raise ValueError("待核读的画面位置或布局不一致")
    return pixels(fragment)
