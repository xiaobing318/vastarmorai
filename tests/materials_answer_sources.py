"""Inspect synthetic official citations only against the matching chat tool records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
import unicodedata

from tests import materials_answers as answers


_DATE = re.compile(r"(?<!\d)(\d{4})[-./年](\d{1,2})[-./月](\d{1,2})日?(?!\d)")
_STAMP = re.compile(
    r"(?:^|(?<=[\s\[(【,:。]))(?:\d{4}-\d{2}-\d{2}\s*核验|核验日期\s*:\s*\d{4}-\d{2}-\d{2})"
    r"(?=$|[\s\])】,.。])"
)
_PDF = re.compile(r"(?<![a-zA-Z])PDF\s*(?=第\s*\d+\s*页)", re.I)
_ATTACHMENT = re.compile(r"\[官网原件\]\((https?://[^\s()]+)\)$")


@dataclass(frozen=True, repr=False)
class _Source:
    page: str
    original: str
    locator: str
    verified: str
    title: str
    path: str


def _compact(text):
    return re.sub(r"\s+", "", text)


def _sources(rows, rig, expected):
    """An unrelated result or the document collection date cannot supply a claim's verification date."""
    if not answers.evidence({"results": rows}, rig, expected):
        return
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("content"), str):
            continue
        page = row.get("sourceUrl", "")
        title = row.get("title", "")
        path = row.get("relativePath", "")
        if not all(isinstance(s, str) for s in (page, title, path)):
            continue
        for line in unicodedata.normalize("NFKC", row["content"]).splitlines():
            if not answers.evidence({"results": [{"content": line}]}, rig, expected):
                continue
            header = answers._REVIEW.match(line.strip())
            attachment = _ATTACHMENT.search(line.strip())
            if header and attachment and not header["condition"]:
                try:
                    verified = date.fromisoformat(header["date"])
                except ValueError:
                    continue
                yield _Source(page, attachment[1], _compact(header["locator"]), verified.isoformat(), title, path)
            elif page:
                yield _Source(page, "", "", "", title, path)


def _day(token):
    try:
        return date(*map(int, token.groups())).isoformat()
    except ValueError:
        return ""


def _references(raw, sources):
    links = [m[0].strip("<>").rstrip(".,;") for m in answers._LINK.finditer(raw)]
    body = answers._LINK.sub(" ", raw)
    dates = [_day(m) for m in _DATE.finditer(body)]
    pages = [_compact(m[0]) for m in answers._LOCATOR.finditer(body)]
    owners = [
        source for source in sources
        if all(link in (source.page, source.original) for link in links)
        and all(value and value == source.verified for value in dates)
        and all(page == source.locator.removeprefix("PDF") for page in pages)
    ]
    return dict(
        sourceRows=len(sources), singleRow=bool(owners and (dates or links or pages)),
        dates=len(dates), links=len(links), pages=len(pages), datedReviews=len(_STAMP.findall(body)),
        toolTitle=any(s.title and s.title in body for s in sources),
        toolPath=any(s.path and s.path in body for s in sources),
        dateHits=sum(bool(day) and any(day == s.verified for s in sources) for day in dates),
        pageHits=sum(any(page == s.locator.removeprefix("PDF") for s in sources) for page in pages),
        documentLinks=sum(any(link == s.page for s in sources) for link in links),
        originalLinks=sum(any(link == s.original for s in sources) for link in links),
    )


def diagnose(response, rows, rig, expected):
    """Counts and fixed flags only. Never include model text, raw numbers, dates or resource identifiers."""
    if answers.assess(response, expected, rig=rig)["answerStatus"] in ("missing", "unsafe"):
        return {}
    raw = unicodedata.normalize("NFKC", response)
    refs = _references(raw, list(_sources(rows, rig, expected)))
    value = Decimal(answers._NUMBER.search(expected)[0])
    text = answers._claim(raw, {})
    readings = [m[0].replace("−", "-") for m in answers._NUMBER.finditer(text)
                if re.match(r"\s*L/min", text[m.end():])]
    refs.update(
        equalRates=sum(len(v) <= 32 and Decimal(v) == value for v in readings),
        otherRates=sum(len(v) > 32 or Decimal(v) != value for v in readings),
        reviewCue=bool(re.search(r"核验|核实|验证", text)), table=bool(re.search(r"[|\t]", text)),
    )
    # Diagnostic only. Require an exact review date with an explicit role, plus an original link or
    # page from that same claim. Re-run the entire strict evaluator with all other values intact.
    if (refs["singleRow"] and refs["dates"] == refs["datedReviews"] == 1
            and (refs["originalLinks"] or refs["pages"])):
        candidate = _STAMP.sub(" 来源 ", _PDF.sub("", raw))
        refs["diagnosticOnly"] = answers.assess(candidate, expected, rig=rig)
    return refs


# Verify a separate trailing source block before the reading evaluator sees the answer.
# This grammar intentionally covers only the link contexts checked in the chat UI.
_PAGE_LABELS = {"官网", "官网页面", "页面", "官网链接"}
_FILE_LABELS = {"官网原件", "原件", "附件", "原件链接", "PDF"}
_GENERIC = {"", "来源", "出处", "参考", "链接", "引用"}
_URL = r"https?://[a-zA-Z0-9._~:?#@!$&'*=+%/-]+"
_PAGE = r"(?:官网(?:原件)?[ \t]*)?(?:PDF[ \t]*)?(第[ \t]*[0-9]+[ \t]*页)"
_ISO = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_REVIEW_DATE = rf"(?:{_ISO}[ \t]*核验|核验(?:日期|时间|于)[ \t]*[:：]?[ \t]*{_ISO})"
_REF = re.compile(
    rf"(?P<place>{_PAGE})|(?P<stamp>{_REVIEW_DATE})|"
    r"(?P<heading>来源|出处|参考|引用|官网页面|官网原件|官网|原件|页面|附件)(?=[：:])|"
    rf"\[(?P<label>[^\[\]\r\n]+)\]\((?P<markdown>{_URL})\)|<(?P<angle>{_URL})>|(?P<plain>{_URL})"
)
_GAP = re.compile(r"[ \t\n\r:：,，、;；。()（）\-]*")
_CODE = re.compile(r"^ {4}|^ *(?:~~~|>|#{1,6}\s)|\\|!\[")
_INLINE = re.compile(r"(?<!`)`([^`\r\n]+)`(?!`)")
_EMBEDDED = re.compile(rf"https?://|{_PAGE}|{_ISO}", re.I)


def _groups(text, start, tokens):
    """Check delimiters outside complete tokens only. The body is never part of the footer."""
    grouped = set()
    closing = None
    opened = None
    previous = start
    for index, token in enumerate([*tokens, None]):
        end = token.start() if token else len(text)
        gap = text[previous:end]
        if not _GAP.fullmatch(gap) or (token and not gap and previous != start):
            return None
        for char in gap:
            if char in "(（":
                if closing:
                    return None
                opened = index
                closing = ")" if char == "(" else "）"
            elif char in ")）":
                if char != closing or opened == index or tokens[index - 1]["heading"]:
                    return None
                grouped.update(tokens[opened:index])
                closing = None
            elif closing and char in "\r\n":
                return None
        if token:
            previous = token.end()
    return None if closing else grouped


def _unsafe_markup(line):
    expanded = line.expandtabs(4)
    if _CODE.search(expanded):
        return True
    # Five spaces after a list marker start a code block. Do not count nested lists as links.
    return bool(re.match(r"^ {0,3}-(?: {5}| +- )", expanded))


def _footer(text):
    """Return contiguous spans. No split within a word, unit, URL or a footer followed by another claim."""
    tokens = list(_REF.finditer(text))
    # Markdown indentation uses four-column tab stops. Keep original offsets and link targets.
    if not tokens or any(_unsafe_markup(line) for line in text.splitlines()):
        return None
    start = tokens[0].start()
    # The first Markdown bullet belongs to the source list, like the following bullets.
    line = text.rfind("\n", 0, start) + 1
    if line and re.fullmatch(r" {0,3}- {1,4}", text[line:start].expandtabs(4)):
        start = line
    while start and text[start-1] in "(（":
        start -= 1
    if start and text[start-1] not in " \t\r\n。；;，,：" and text[start] not in "(（":
        return None
    # Account for every backtick, including those in the footer. Only a closed,
    # single-line reading in the body can precede an independently rendered link.
    spans = _INLINE.findall(text[:start])
    if text.count("`") != 2 * len(spans) or any(not answers.inline_rate(span) for span in spans):
        return None
    if _EMBEDDED.search(text[:start]):
        return None
    grouped = _groups(text, start, tokens)
    if grouped is None:
        return None
    for token in tokens:
        if token["plain"] and (
            token.start() and text[token.start()-1] not in " \n\r：" or
            token.end() < len(text) and text[token.end()] not in " \r\n"
        ):
            return None
    return text[:start], tokens, grouped


# A manual can identify the verified page before the reading. Keep the reading
# intact and bind both metadata tokens to the same trailing source as before.
_MANUAL_LEAD = re.compile(
    rf"(?:根据|依据)官网(?:显卡)?使用说明书（PDF *第 *[0-9]+ *页， *{_ISO} *核验）：\r?\n\r?\n"
)
_MANUAL_LIST = re.compile(
    rf"来源：\r?\n- \[[^\[\]\r\n]+\]\({_URL}\)"
    rf"(?: \[官网原件\]\({_URL}\)|（官网原件：<{_URL}>）|（官网原件： {_URL} ）)?"
)


def _prefaced(text):
    header = _MANUAL_LEAD.match(text)
    if not header:
        return None
    rest = text[header.end():]
    found = _footer(rest)
    if not found:
        return None
    claim, tokens, grouped = found
    # The link list must begin in a new paragraph. A bare URL touching a
    # full-width closing parenthesis includes that character in the chat UI.
    if (not re.fullmatch(r"[^\r\n]+\r?\n\r?\n", claim)
            or not _MANUAL_LIST.fullmatch(rest[len(claim):])
            or any(t["place"] or t["stamp"] for t in tokens)):
        return None
    return claim, [*_REF.finditer(header[0]), *tokens], grouped


def verify(response, rows, rig, expected):
    """Return a transient claim and a redacted report. Unexplained prose must reach the reading check."""
    def fail(status, body=response):
        return body, {"matched": False, "status": status}

    if not isinstance(response, str) or not response.strip():
        return fail("missing")
    if answers.assess(response, expected, rig=rig)["answerStatus"] == "unsafe":
        return fail("unsafe")
    found = _footer(response)
    prefaced = not found
    if prefaced:
        found = _prefaced(response)
    if not found:
        return fail("unverifiedBlock")
    claim, tokens, grouped = found
    records = {s for s in _sources(rows, rig, expected) if s.page and s.original and s.title and s.path}
    # A wrong address cannot certify a source. A separate list of plain addresses still
    # leaves the preceding reading intact, unlike an unknown label or unbound date.
    simple = all(not t["place"] and not t["stamp"] and (t["label"] or "") in
                 _GENERIC | _PAGE_LABELS | _FILE_LABELS for t in tokens)
    if not records:
        return fail("unboundSource", claim if simple else response)
    if any(s.title in claim for s in records):
        return fail("misplacedTitle")
    # Distinct page URLs are independent requirements. Never borrow a title, page number
    # or date across records, including records that happen to share a document URL.
    required = {s.page for s in records}
    pages, originals = set(), set()
    heading = ""
    for token in tokens:
        if token["heading"]:
            if heading and heading not in _GENERIC:
                return fail("unknownRole")
            heading = token[0]
            continue
        if token["place"] or token["stamp"]:
            if len(required) != 1:
                return fail("ambiguousSource")
            if token["place"]:
                locator = _compact(re.search(_PAGE, token[0])[1])
                if prefaced:
                    records = {s for s in records if s.locator == "PDF" + locator}
                else:
                    records = {s for s in records if s.locator.removeprefix("PDF") == locator}
            else:
                verified = re.search(_ISO, token[0])[0]
                records = {s for s in records if s.verified == verified}
            if not records:
                return fail("wrongMetadata")
            continue
        url = token["markdown"] or token["angle"] or token["plain"]
        label = token["label"] or ""
        if url in required:
            pages.add(url)
            matching = {s for s in records if s.page == url}
            if label not in _GENERIC | _PAGE_LABELS:
                matching = {s for s in matching if s.title == label}
            if not matching or heading in _FILE_LABELS:
                return fail("wrongPageLabel")
            records = {s for s in records if s.page != url} | matching
        elif any(s.original == url for s in records):
            if token in grouped and heading not in _FILE_LABELS and label not in _FILE_LABELS:
                return fail("unknownRole")
            originals.add(url)
            if label not in _GENERIC | _FILE_LABELS or heading in _PAGE_LABELS:
                return fail("wrongOriginalLabel")
            owners = {s.page for s in records if s.original == url}
            if len(owners) != 1:
                return fail("ambiguousSource")
            records = {s for s in records if s.page not in owners or s.original == url}
        else:
            return fail("wrongTarget", claim if simple else response)
        heading = ""
    if prefaced and len(records) != 1:
        return fail("ambiguousSource")
    if heading or pages != required:
        return fail("missingPage", claim if simple else response)
    return claim, {"matched": True, "status": "verified", "pages": len(pages), "originals": len(originals)}
