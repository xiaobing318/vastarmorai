"""Keep excluded text and unfinished picture reads tied to the original layout."""

from hashlib import sha256

from vastarmorai_mcp_materials import database

from .knowledge_files import iter_fragments
from .schema import encode
from .summary_policy import MAX_ATTEMPTS


def layout_id(digest, assets, layout):
    return sha256(encode([digest, assets, layout]).encode()).hexdigest()


def _count(value):
    return type(value) is int and 1 <= value <= MAX_ATTEMPTS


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
