"""Select complete specification rows and relevant excerpts within the display budget."""
from __future__ import annotations

from .documents import _LABELLED_LIST_ITEM, _two_column_table_cells
from .query import _query_tokens
from .records import ReviewedField, _Query
from .terms import _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS, _normalise, _search_text


def _truncate(value: str, limit: int) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    if limit <= 1:
        return "…"[:limit], True
    return value[: limit - 1].rstrip() + "…", True


def _parameter_audit(body: str) -> str:
    """Keep the exact section, including any qualifications under its subheadings."""
    heading = "\n## 参数附件核验\n"
    _, marker, rest = ("\n" + body).partition(heading)
    if not marker or heading in rest:
        return ""
    section = rest.partition("\n## ")[0].rstrip()
    return marker[1:] + section if section else ""


def _parameter_passage(body: str, audit: str, requests: tuple[frozenset[str], ...],
                       limit: int, reviews: tuple[ReviewedField, ...]) -> str:
    """Put the audit ahead of footer matches and never cut through a cell."""
    if len(audit) > limit:
        return audit[:limit - 1].rpartition("\n")[0] + "\n…"
    remaining = limit - len(audit) - 1
    if remaining < 2:
        return audit
    identity = _specification_passage(body, requests, remaining, reviews)
    return identity + "\n" + audit


def _specification_passage(body: str, requests: tuple[frozenset[str], ...], limit: int,
                           reviews: tuple[ReviewedField, ...] = ()) -> str:
    """Use complete identity and specification lines, never a series marketing paragraph."""
    priority = frozenset({"title", "产品编号"}).union(*requests)
    labels = priority.union({"所属系列"}, _COLOR_FIELD_LABELS, _CAPACITY_FIELD_LABELS)
    rows: dict[str, str] = {}
    approved = {row.line: row.label for row in reviews if row.line}
    citations = []
    for line in body.splitlines():
        if line in approved:
            if approved[line] in labels:
                citations.append(line)
            continue
        if line.startswith("# "):
            key = "title"
        elif cells := _two_column_table_cells(line):
            key = _normalise(cells[0])
        elif pair := _LABELLED_LIST_ITEM.match(line):
            key = _normalise(pair[1])
        else:
            continue
        if key in labels:
            rows.setdefault(key, line)
    selected: list[str] = []
    requested = [line for key, line in rows.items() if key in priority]
    context = [line for key, line in rows.items() if key not in priority]
    for line in (*requested, *citations, *context):
        cost = len(line) + (3 if selected else 0)
        if cost + 2 <= limit:
            selected.append(line)
            limit -= cost
    return "\n…\n".join(selected) + "\n…"


def _relevant_content(body: str, query: _Query, limit: int) -> tuple[str, bool]:
    """Return a contiguous passage so truncation retains the answering section."""
    if len(body) <= limit or not query.text or limit < 8:
        return _truncate(body, limit)
    identity_tokens = _query_tokens(" ".join((*query.skus, *query.gpus)).replace(":", " "))
    focus = set(query.tokens - identity_tokens)
    for words, target in (
        (("长度", "长宽高", "尺寸"), "尺寸"),
        (("供电", "电源", "功率"), "电源"),
        (("接口", "输出"), "接口"),
    ):
        if any(word in query.text for word in words):
            focus.add(target)
    lines = body.splitlines(keepends=True)
    offset = 0
    best_score = 0.0
    best_offset = 0
    heading_offset = 0
    best_heading = 0
    for line in lines:
        text = _search_text(line)
        if line.startswith("#"):
            heading_offset = offset
        score = sum(min(text.count(token), 2) for token in focus)
        # A field row with a value is more useful than a section heading alone.
        if line.lstrip().startswith("|") and score:
            score += 0.5
        if score > best_score:
            best_score, best_offset, best_heading = score, offset, heading_offset
        offset += len(line)
    start = max(0, best_offset - min(120, limit // 4))
    if best_offset - best_heading < limit // 3:
        start = best_heading
    if start == 0:
        return _truncate(body, limit)
    # Retain complete context from a line boundary when it fits the passage.
    previous_newline = body.rfind("\n", 0, start)
    if previous_newline >= 0 and start - previous_newline < limit // 4:
        start = previous_newline + 1
    allowance = limit - 2
    passage = body[start : start + allowance].rstrip()
    return "…" + passage + ("…" if start + allowance < len(body) else ""), True


def _excerpt(body: str, query: str, prepared: _Query, limit: int = 360) -> str:
    compact = " ".join(body.split())
    if not compact:
        return ""
    folded = compact.casefold()
    # Prefer the caller's own wording, then the normalised query, then its
    # longest matching token, and only then the start of the content view.
    # Identity tokens come last because a product leaf repeats its own SKU.
    position = -1
    for phrase in (" ".join(query.split()).casefold(), prepared.text):
        if phrase:
            position = folded.find(phrase)
            if position >= 0:
                break
    if position < 0:
        identity_tokens = _query_tokens(" ".join((*prepared.skus, *prepared.gpus)).replace(":", " "))
        tokens = sorted(prepared.tokens, key=lambda token: (token in identity_tokens, -len(token), token))
        position = next((index for token in tokens if (index := folded.find(token)) >= 0), 0)
    start = max(0, position - 80)
    excerpt = compact[start : start + limit]
    if start:
        excerpt = "…" + excerpt
    if start + limit < len(compact):
        excerpt += "…"
    return excerpt
