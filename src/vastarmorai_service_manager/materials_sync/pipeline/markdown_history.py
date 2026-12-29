"""Reopen the two Markdown interpretations on the same original. Only denials can cross layouts."""

from hashlib import sha256

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.fragment_scope import frame_key


def applicable(item):
    name = item.get("name", "")
    return name.lower().endswith((".md", ".markdown")) and not name.startswith("https://")


def read(item, path):
    from ..reviews_cache import original

    with database.reader(path) as db:
        return original(db, item["digest"])


def compact(value):
    # Sentence wrapping and Markdown line endings may change whitespace, never the other characters.
    return "".join(value.split())


def links(item):
    if "relatedDigests" in item:
        return item["relatedDigests"]
    return [{"name": name, "digest": sha256(raw).hexdigest()} for name, raw in item.get("related", {}).items()]


def edition(item, data, *, legacy):
    from ..knowledge_files import iter_fragments
    from ..knowledge_projection import layout_id

    digest = sha256(data).hexdigest()
    if digest != item.get("digest", digest):
        raise ValueError("录入原件摘要不符")
    # Before row extraction, Markdown and plain text used exactly the same reader.
    views = list(iter_fragments("source.txt" if legacy else item["name"], data))
    outline = [dict(location=p["location"], visual=False, records=False, text=p["text"]) for p in views]
    return layout_id(digest, links(item), outline), views


def reopen(item, part, data, fragment):
    """Only reopen old prose by its entire sealed literal sequence, including the former cut flags."""
    from ..knowledge_understand import extract

    if not applicable(item) or any(part.get("rows", ())):
        return fragment
    shifted = fragment["text"] != part["text"]
    if not (shifted or fragment.get("markdownRows") or fragment.get("markdownSplit")):
        return fragment
    if not shifted and fragment.get("markdownSplit") and part.get("unreviewedText"):
        current = extract(fragment)
        if all(part.get(k) == current[k] for k in ("literalCount", "candidates", "rows", "unreviewedText")):
            return fragment
    if fragment["location"] != part["location"] or shifted and fragment not in edition(item, data, legacy=False)[1]:
        raise ValueError("原件片段与副本不一致")
    return legacy_view(item, part, data)


def legacy_view(item, part, data):
    """A legacy position can be absent from the current reader's shorter outline."""
    from ..knowledge_understand import extract

    if not applicable(item) or any(part.get("rows", ())) or not item.get("skipLayout"):
        raise ValueError("原件片段已更改")
    seal, views = edition(item, data, legacy=True)
    view = next((p for p in views if p["location"] == part["location"]), None)
    if not view or seal != item.get("skipLayout"):
        raise ValueError("原件布局与旧段落不一致")
    old = extract(view)
    if (any(part.get(key) != old[key] for key in ("literalCount", "candidates", "rows"))
            or any(type(n) is not int for n in part["rows"]) or type(part["literalCount"]) is not int):
        raise ValueError("原件旧段落与核读证据不符")
    return view


def intervals(views):
    start = 0
    for view in views:
        stop = start + len(compact(view["text"]))
        yield start, stop, view
        start = stop


def restrictions(item, target, data, sources, retained=None, *, mapped=None):
    """A lone CR could shift the physical cuts. Check both seals before mapping a restricted range."""
    from .. import knowledge_retained, review_safety

    if not applicable(item) or not target or b"\r" not in data or b"|" not in data:
        return {}
    prior = [p for p in sources if p.get("skipLayout") and p["skipLayout"] != target]
    if not (prior or retained):
        return {}
    old, pages = edition(item, data, legacy=True)
    new, current = edition(item, data, legacy=False)
    if old == new or target not in (old, new):
        return {}
    if target == old:
        old, pages, current = new, current, pages
    denied = review_safety.restrictions(*(p for p in prior if p["skipLayout"] == old),
                                        knowledge_retained.evidence(retained, old, pages))
    limits = [(left, right, key) for left, right, p in intervals(pages) if (key := frame_key(p)) in denied]
    result = {}
    for start, stop, part in intervals(current):
        for left, right, key in limits:
            if left < stop and start < right:
                review_safety.restrict(part, denied[key])
                result[frame_key(part)] = part["safety"]
                if mapped is not None:
                    mapped.setdefault(knowledge_retained._frame(old, key), set()).add(frame_key(part))
    return {"_holds": review_safety.pack(result)}


def spans(view, offset):
    """Locate consecutive literals once, using the real row and heading offsets for repeated labels."""
    from ..knowledge_understand import extract

    part = extract(view)
    text = view["text"]
    raw = compact(text)
    rows = {n: (left, right, heading) for n, left, right, heading in view.get("markdownRows", ())}
    # Sparse lookup keeps the repeated title and every physical body at their own source positions.
    points = {edge for a, b, h in rows.values() for edge in (a, b, *(h or ()))}
    positions = {}
    previous = count = 0
    for edge in sorted(points):
        count += len(compact(text[previous:edge]))
        positions[edge] = count
        previous = edge
    start = 0
    if part["unreviewedText"] and part["unreviewedText"][0][0] == 0:
        start = len(compact(text[:part["unreviewedText"][0][1]]))
    for i, (value, row) in enumerate(zip(part["candidates"], part["rows"], strict=True)):
        title = None
        if row:
            left, right, heading = rows[row]
            start, stop = positions[left], positions[right]
            if heading and "\n" in value:
                title = tuple(offset + positions[p] for p in heading)
        else:
            token = compact(value)
            start = raw.index(token, start)
            stop = start + len(token)
        yield part, i, offset + start, offset + stop, title
        start = stop
