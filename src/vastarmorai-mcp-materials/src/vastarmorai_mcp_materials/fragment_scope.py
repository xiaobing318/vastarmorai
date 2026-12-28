"""Separate private intake records and incomplete frames from serviceable evidence."""

import re

from . import evidence_projection


def searchable(item: dict) -> bool:
    """Older completed pairs can lack a state. Older pending pairs still contain extracted text."""
    return item.get("state") not in ("pending", "skipped")


_PAGE = re.compile(r"(PDF 第 [1-9][0-9]* 页)(?: 第 [1-9][0-9]* 段)?")
_SLIDE = re.compile(r"幻灯片 [1-9][0-9]* 整页")
_IMAGE = re.compile(
    r"((?:图片|(?:网页|文档正文 |幻灯片 [1-9][0-9]* |工作表 .+ )插图 [1-9][0-9]*)"
    r"(?: 第 [1-9][0-9]* 帧)?|视频 第 [1-9][0-9]* 帧) (?:总览|局部 [0-9]+,[0-9]+,[0-9]+,[0-9]+)", re.DOTALL,
)


def location(label: str) -> str:
    """Resolve the source page, slide or numbered frame, keeping illustrations distinct."""
    if page := _PAGE.fullmatch(label):
        return page[1]
    if _SLIDE.fullmatch(label):
        return label
    if image := _IMAGE.fullmatch(label):
        return image[1] + " 总览"
    return ""


def veto_scope(label: str) -> str:
    """An embedded picture, slide text and the whole slide can reveal the same content."""
    if slide := re.match(r"(幻灯片 [1-9][0-9]*)(?: |$)", label):
        return slide[1] + " 整页"
    return location(label)


def frame_key(part: dict) -> tuple:
    """Keep the physical page, frame and archive member even when the stored indices are sparse."""
    label = part.get("location", "")
    return part.get("url"), part.get("name"), part.get("sha256"), location(label) or label


def blocked_frames(item: dict) -> set[tuple]:
    """One omitted segment prevents reloading the whole frame, even through a retained sibling."""
    return {frame_key({"location": part} if isinstance(part, str) else part)
            for part in item.get("skipped", ())}


def optional_charts(parts, skipped, details=()) -> set[tuple]:
    """A joint chart read may omit the optional crop explanation without rejecting the overview.

    Only the independent overview text survives. The complete frame stays blocked for image
    retrieval, new observations, verification and preview. Unknown legacy gaps stay blocked.
    """
    reasons = {row["location"]: row for row in details}
    charts = {frame_key(part) for part in parts if isinstance(part, dict) and part.get("visual")
              and (part.get("records") or part.get("chart") is True)
              and isinstance(part.get("location"), str) and part["location"].endswith(" 总览")}
    if not charts:
        return set()
    optional, seen = set(), set()
    for gap in skipped:
        if isinstance(gap, str):
            gap = reasons.get(gap, {"location": gap})
        key = frame_key(gap)
        if (key in charts and key not in seen and gap.get("reason") == "detail"
                and " 局部 " in gap["location"] and type(gap.get("attempts")) is int and gap["attempts"] > 0):
            optional.add(key)
        else:
            optional.discard(key)
        seen.add(key)
    return optional


def worksheet_holds(parts, denied, skipped=()):
    """Each uploaded column depends on its title and row labels, which may span several chunks."""
    sheets = {}
    for part in parts:
        if part.get("worksheet") and not part.get("url"):
            key = frame_key(part)
            sheet = re.sub(r" 行 \d+–\d+$", "", key[-1])
            sheets.setdefault((*key[:3], sheet), []).append(key)
    if not sheets:
        return {}
    reasons = {}
    for label in skipped:
        if isinstance(label, str):
            sheet = re.sub(r"(?: 行 \d+–\d+)?(?: 第 \d+ 段)?$", "", label)
            reasons[(None, None, None, sheet)] = "unknown"
    for key, verdict in denied.items():
        sheet = re.sub(r"(?: 行 \d+–\d+)?(?: 第 \d+ 段)?$", "", key[-1])
        source = *key[:3], sheet
        if reasons.get(source) != "blocked":
            reasons[source] = verdict
    return {part: reasons[sheet] for sheet, members in sheets.items() if sheet in reasons for part in members}


def safety_blocks(item: dict) -> set[tuple]:
    """A new decision must explicitly allow the position. Legacy copies have no safety field."""
    denied = {frame_key(part): part["safety"] for key in ("fragments", "skipped", "skipDetails")
              for part in item.get(key, ()) if isinstance(part, dict) and part.get("safety", "allowed") != "allowed"}
    if denied or item.get("skipped"):
        denied.update(worksheet_holds(item.get("fragments", ()), denied, item.get("skipped", ())))
    return set(denied)


def unavailable_frames(item: dict) -> set[tuple]:
    incomplete = {frame_key(part) for part in item.get("fragments", ()) if part.get("frameBlocked")
                  and (part.get("visual") or location(part.get("location", "")))}
    return blocked_frames(item) | safety_blocks(item) | incomplete


def isolated_copy(item: dict, *, official: bool = False) -> dict:
    """Project legacy summaries without editing sealed originals or renumbering any position.

    Older manual readers sent the first and last summaries to later passages, including after
    sparse retries. Their provenance cannot be reconstructed from the final ordering alone.
    Website readers used only the page title. Independent chart and picture reads had no neighbours.
    """
    if not item.get("skipped"):
        return item
    parts = item["fragments"]
    blocked = blocked_frames(item) - optional_charts(parts, item["skipped"], item.get("skipDetails", ()))
    projected = None
    for index, part in enumerate(parts):
        visual = part.get("visual")
        mixed = visual and frame_key(part) in blocked
        independent = part.get("records") or visual and part["location"].endswith(" 总览")
        downstream = projected is not None and not official and not independent
        if (mixed or downstream) and (part.get("summary") or part.get("uncertain")):
            if projected is None:
                projected = parts.copy()
            projected[index] = dict(part, summary="", uncertain="")
    if projected is None:
        return item
    return dict(item, fragments=projected, overview="")


def serving_copy(item: dict, *, official: bool = False, layout: str | None = None) -> dict:
    """Preserve physical indices when filtering all channels of a sealed private copy."""
    if isinstance(item, evidence_projection.Projection):
        return item
    original = item.get("binding" if official else "skipLayout")
    denied = safety_blocks(item)
    gaps = {gap["position"] for gap in item.get("skipped", ())
            if isinstance(gap, dict) and type(gap.get("position")) is int}
    if len(gaps) != len(item.get("skipped", ())):
        layout = None
    position = 0
    parts = []
    for part in item["fragments"]:
        while position in gaps:
            position += 1
        held = (not searchable(item) or item.get("restriction") or frame_key(part) in denied
                or "owner" in part and part["owner"] != item.get("id"))
        view = evidence_projection.project(part, original, official=official, denied=held)
        if held or not evidence_projection.complete_inputs(item, part, official=official, layout=layout,
                                                           position=position):
            view["frameBlocked"] = True
        elif not official and "pixelDigest" in part:
            view["pixelDigest"] = part["pixelDigest"]
        parts.append(view)
        position += 1
    if not official:
        complete = {frame_key(p) for p in parts if p.get("records") or p.get("observations")
                    or p.get("approved" if "插图 " in p.get("location", "") else "facts")}
        for part in parts:
            if frame_key(part) not in complete:
                part["frameBlocked"] = True
    fields = ("id", "dataset", "name", "digest", "relatedDigests", "model", "processor", "binding", "state",
              "skipLayout", "skipped", "skipDetails", "hasVisual", "publishedAt", "restriction")
    projected = evidence_projection.Projection((key, item[key]) for key in fields if key in item)
    if not official and "frameSet" in item:
        from .manual_frames import seal

        projected["frameSeal"] = seal(item)
        # Sparse or hidden pages never inherit the next visible page's grant.
        stored = {frame["location"] for frame in item["frameSet"]["frames"]}
        if any(veto_scope(part["location"]) not in stored for part in parts):
            raise ValueError("录入资料的位置与封存画面不符")
    projected.update(fragments=parts)
    return projected


def checked_part(item: dict, index: int) -> dict:
    """Guard every path that reopens original pixels, including delayed requests."""
    if not searchable(item) or type(index) is not int or not 0 <= index < len(item["fragments"]):
        raise ValueError("原件片段不可用")
    view = serving_copy(item, official="binding" in item and "id" not in item)
    part = view["fragments"][index]
    if frame_key(part) in unavailable_frames(view):
        raise ValueError("画面包含未采纳的位置")
    return part
