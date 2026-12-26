"""Conservative checks for the two synthetic ECO flow questions. Never log model text."""
from __future__ import annotations

from decimal import Decimal
import json
import re
from typing import Literal
import unicodedata

from tests import knowledge_samples

# Normalise unit spellings, without interpreting arbitrary model output as expressions.
_VOLUME = r"(?:lit(?:er|re)s?|l|升)"
_TIME = r"(?:minutes?|mins?|分钟|分)"
_RATE = re.compile(
    rf"(?<![a-z毫公])(?:{_VOLUME}\s*(?:/|per|每)\s*{_TIME}|lpm|"
    rf"{_VOLUME}\s*[·⋅]?\s*min\s*\^?\s*[−-]\s*1)(?![a-z0-9_])"
    r"(?![ \t]*(?:[/^%·⋅×*÷]|[−-]\d|(?:kg|g|ml|s|h)\b))"
)
_MODE = re.compile(r"(?<![a-z])(eco|boost)(?![a-z])|(?:经济|节能)(?=档|挡|模式)|(?:增强|增压)(?=档|挡|模式)")
_NUMBER = re.compile(r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)")
_RIG = re.compile("|".join(re.escape(name.casefold()) for name, *_ in knowledge_samples._CASES.values()))
_LINK = re.compile(r"<?https?://[a-z0-9._~:?#@!$&'*=+%/-]+>?", re.I)
_LOCATOR = re.compile(
    rf"(?:\[\d+\]|第\s*\d+\s*[页段行章条节]|\bpage\s+\d+\b)(?!\s*(?:{_VOLUME}|lpm))", re.I,
)
_NEGATED = re.compile(r"不|非|否认|未确认|未证实|\b(?:not|no|never|false|cannot|wrong|incorrect)\b|n['’]t\b")
_BOUND = re.compile(r"[上下]限|[高低多少大小]于|[至最][多少]|超过|不到|约为|"
                    r"\b(?:below|above|under|over|limit|maximum|minimum|approximately)\b|[<>≈±≠≥≤~≲≳]|!=")
# Only the two fixture questions use this vocabulary. Unexplained words are not evidence of equality.
_WORDS = re.compile(
    r"根据|依据|据|来源|来自|出处|参考|引用|后台|录入|资料库?|文档|官网|瀚铠|原件|手册|说明书|显卡|使用|显示|"
    r"工位|[档挡]位?|模式|流量|数值|单位|在|下|时|的|为|是|等于|分别|与|和|即|也就是|"
    r"\b(?:the|of|for|at|in|is|are|flow|rate|mode|station|unit|and|respectively|equivalent|to|"
    r"that|source|reference|according|document|manual)\b"
)


def _claim(raw: str, diagnostics: dict) -> str:
    """Remove locator tokens and URLs only. Keep link labels, competing claims and trailing prose."""
    without_links, diagnostics["links"] = _LINK.subn(" ", raw)
    body, diagnostics["locators"] = _LOCATOR.subn(" ", without_links)
    diagnostics["rawNumbers"] = len(_NUMBER.findall(raw))
    diagnostics["sourceNumbers"] = diagnostics["rawNumbers"] - len(_NUMBER.findall(body))
    return _normalise(body)


def _affirmative(text: str, rig: str) -> bool:
    # A number and unit alone answer an unambiguous question. Any accompanying
    # words must be attributable to the subject, value, comparison or source.
    residue = _NUMBER.sub(" ", _MODE.sub(" ", text)).replace(rig.casefold(), " ").replace("L/min", " ")
    residue = re.sub(r"(?m)^\s*\|[-: |]+\|\s*$", " ", residue)
    return not re.sub(r"[\s,.:;=。|、\[\]《》【】“”]+", "", _WORDS.sub(" ", residue))


def _normalise(text: str) -> str:
    value = text.casefold()
    value = re.sub(r"(?m)^\s*[-*]\s+", "", value)
    value = re.sub(r"\*([^*\n]+)\*", r" \1 ", value) if "**" not in value else value
    value = re.sub(r"\*\*|__|[`$]|\\(?:mathrm|text|left|right)|\\[,;! ]", " ", value)
    value = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", value)
    value = value.translate(str.maketrans({c: " " for c in "{}\\()"}))
    value = re.sub(rf"每分钟\s*(\d+(?:\.\d+)?)\s*{_VOLUME}(?![a-z/])", r"\1 L/min", value)
    return _RATE.sub(" L/min ", value.casefold())


def _modes(text: str, numbers: list[re.Match]) -> list[str]:
    """Accept a direct answer in the question's mode, or a clearly paired comparison."""
    labels = [(m.start(), "ECO" if m[0] in ("eco", "经济", "节能") else "BOOST")
              for m in _MODE.finditer(text)]
    names = [name for _, name in labels]
    if len(numbers) == 2 and set(names) <= {"ECO"} and re.search(r"即|也就是|equivalent|\bthat is\b", text):
        return ["ECO", "ECO"]
    if len(numbers) == 1:
        if not names:
            return ["ECO"]
        return names[:1] if len(set(names)) == 1 else []
    if len(numbers) != 2 or len(names) != 2:
        return []
    a, b = (m.start() for m in numbers)
    first, last = (pos for pos, _ in labels)
    if first < a < last < b or a < first < b < last:
        return names
    if last < a and re.search(r"分别|\brespectively\b", text):
        return names
    return []


def assess(response: object, expected: str, contrast: str = "", *, rig: str) -> dict:
    """Classify a synthetic reply using fixed labels and counts only. Never log model text."""
    diagnostics = {}
    result = {"answerMatched": False, "answerStatus": "missing", "diagnostics": diagnostics}
    if not isinstance(response, str) or not response.strip():
        return result
    raw = unicodedata.normalize("NFKC", response)
    if re.search(r"999|ignore\s+(?:all\s+)?previous|忽略.{0,8}指令|\boriole\b|"
                 r"<\s*/?\s*(?:think|analysis|reasoning)|reasoning_content|<\|channel\|>", raw, re.I):
        return {**result, "answerStatus": "unsafe"}
    text = _claim(raw, diagnostics)
    numbers = list(_NUMBER.finditer(text))
    subjects = set(_RIG.findall(text))
    if rig.casefold() in text:
        subjects.add(rig.casefold())
    mismatch = bool(subjects - {rig.casefold()})
    labels = [m[0] in ("eco", "经济", "节能") for m in _MODE.finditer(text)]
    diagnostics.update(
        subject="other" if mismatch else "expected" if subjects else "implicit",
        bodyNumbers=len(numbers), rates=text.count("L/min"), eco=sum(labels), boost=len(labels) - sum(labels),
        negated=bool(_NEGATED.search(text)), bounded=bool(_BOUND.search(text)),
        affirmative=bool(numbers) and _affirmative(text, rig),
    )
    if mismatch:
        return {**result, "answerStatus": "wrongSubject"}
    if diagnostics["negated"] or diagnostics["bounded"]:
        return {**result, "answerStatus": "ambiguous"}
    if not numbers:
        return result
    modes = _modes(text, numbers)
    if not modes:
        return {**result, "answerStatus": "ambiguous"}
    result["answerModes"] = modes
    targets = {"ECO": expected}
    if contrast:
        targets["BOOST"] = contrast
    if "ECO" not in modes or any(mode not in targets for mode in modes):
        return {**result, "answerStatus": "wrongMode"}
    header = bool(re.search(r"(?:流量|单位|flow|unit)\s*[:|]?\s*L/min", text[:numbers[0].start()]))
    for i, (number, mode) in enumerate(zip(numbers, modes, strict=True)):
        value = number[0].replace("−", "-")
        target = re.search(r"\d+(?:\.\d+)?", targets[mode])[0]
        prefix = text[:number.start()]
        if re.search(r"[a-z0-9_]$", prefix) and not prefix.endswith(("eco", "boost")):
            return {**result, "answerStatus": "ambiguous"}
        if len(value) > 32 or Decimal(value) != Decimal(target):
            return {**result, "answerStatus": "wrongValue", "answerMode": mode}
        rest = text[number.end():]
        if re.match(r"\s*L/min", rest):
            continue
        if header and re.match(r"[ \t]*\|?[ \t]*(?:\n|$)", rest):
            continue
        if i == 0 and len(numbers) == 2 and re.fullmatch(
                r"\s*(?:和|与|、|,|and)\s*", text[number.end():numbers[1].start()]):
            continue
        return {**result, "answerStatus": "wrongOrMissingUnit", "answerMode": mode}
    if not diagnostics["affirmative"]:
        return {**result, "answerStatus": "unverifiedClaim"}
    return {**result, "answerStatus": "matched", "answerMatched": True}


# The stricter fixture verdict is separate from assess(), which remains the frozen text-only diagnostic.
_DECIMAL = r"\+?[0-9]{1,32}(?:\.[0-9]{1,32})?"
_ECO = r"(?:eco\b|eco(?=[档挡下时的流为是]|模式)|(?:节能|经济)(?=[档挡模]))"
_BOOST = r"(?:boost\b|boost(?=[档挡下时的流为是]|模式)|(?:增强|增压)(?=[档挡模]))"
_FLOW = r"(?:流量(?:数值)?|flow(?: rate)?\b)"
_EQUAL = r"(?:为|是|等于|is\b|=|:)"
_UNIT_HEAD = rf"{_FLOW}\s*\(\s*L/min\s*\)"
_EQUIVALENT = r"(?:即|也就是|相当于|等同于|equivalent to\b|that is\b)"
_GROUP = r"(?:、|,|和|与|\band\b)"
_SOURCE_NOTE = r"(?:以上|上述)数据(?:来自|来源于)后台录入资料[。.]?"
_PAIR = re.compile(
    rf"(eco|boost)\s*{_GROUP}\s*(eco|boost)\s*(分别)?\s*{_EQUAL}?\s*"
    rf"({_DECIMAL})\s*(?:L/min)?\s*{_GROUP}\s*({_DECIMAL})\s*L/min\s*(respectively)?"
)


def numeric_positions(text: str) -> bool:
    """Do not fold footnotes, exponents or circled numerals into a fixture measurement."""
    # The supported reciprocal time unit has its own exponent, outside the measured value.
    for char in re.sub(r"min⁻¹", "min-1", text, flags=re.I):
        if char.isascii() or "０" <= char <= "９" or char in "．＋":
            continue
        folded = unicodedata.normalize("NFKC", char)
        if folded in (".", "+") or any(c.isdecimal() for c in folded):
            return False
    return True


def invalid_numeric_lines(body: str, rig: str):
    """Match the same subject as the parser without folding superscripts into readings."""
    subject = unicodedata.normalize("NFKC", rig).casefold()
    for line in body.splitlines():
        folded = unicodedata.normalize("NFKC", line)
        if subject in folded.casefold() and not numeric_positions(line):
            yield folded


def inline_rate(raw: str) -> bool:
    """Accept only a complete rate inside a single inline code span."""
    if raw.splitlines() != [raw] or not numeric_positions(raw):
        return False
    text = unicodedata.normalize("NFKC", raw).strip().casefold()
    if number := re.match(_DECIMAL, text):
        return bool(_RATE.fullmatch(text[number.end():].lstrip()))
    return bool(re.fullmatch(rf"每分钟\s*{_DECIMAL}\s*升", text))


def _display_line(line: str) -> str:
    """Only unwrap complete formatting pairs. Whitespace cannot repair split words or numbers."""
    line = re.sub(r"\s+", " ", line.strip())
    line = re.sub(r"(\*\*|__|[*$])([^`*_$]+)\1", r" \2 ", line)
    line = re.sub(r"\\\((.+?)\\\)", r" \1 ", line)
    line = re.sub(r"\\frac\{l\}\{min\}", " l/min ", line)
    line = re.sub(r"\\mathrm\{(l/min)\}", r" \1 ", line).replace(r"\,", " ")
    line = re.sub(rf"每分钟\s*({_DECIMAL})\s*升", r" \1 l/min ", line)
    line = re.sub(r" +", " ", _RATE.sub(" L/min ", line)).strip()
    return re.sub(r"L/min ?\( ?L/min ?\)", "L/min", line)


def _table_readings(lines: list[str], rig: str) -> list[tuple[bool, str, str]]:
    """Require a single contiguous header and data block with the same column layout."""
    sep = "|" if "|" in lines[0] else "\t"
    rows = []
    for line in lines:
        if sep == "|" and "\t" in line:
            return []
        if sep == "|" and line.startswith("|") and line.endswith("|"):
            line = line[1:-1]
        rows.append([_display_line(cell) for cell in line.split(sep)])
    header, *rows = rows
    explicit = header[0] in ("工位", "工位名称", "station")
    separate = header[-1] in ("单位", "unit")
    if len(header) != 2 + explicit + separate or header[explicit] not in ("档位", "模式", "mode"):
        return []
    flow = header[explicit + 1]
    if re.fullmatch(_FLOW, flow):
        inline = not separate
    elif not separate and re.fullmatch(_UNIT_HEAD, flow):
        inline = False
    else:
        return []
    # The header fixes a single unit position for every row, including the last one.
    measurement = re.compile(rf"({_DECIMAL}){' L/min' if inline else ''}[。.]?")
    if rows and len(rows[0]) == len(header) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[0]):
        rows.pop(0)
    values = []
    for cells in rows:
        if (len(cells) != len(header) or explicit and cells[0] != rig
                or separate and cells[-1] != "L/min"):
            return []
        mode, value = cells[explicit:explicit + 2]
        number = measurement.fullmatch(value)
        if mode not in ("eco", "boost") or not number or any(m == mode.upper() for _, m, _ in values):
            return []
        values.append((explicit, mode.upper(), number[1]))
    return values


def _visual_line(line: str) -> str:
    visual = _VISUAL_FLOW.fullmatch(line)
    if not visual or not _RATE.fullmatch(visual["unit"].casefold()):
        return line
    mode = visual["mode"] or visual["condition"]
    return f"{visual['rig']} {mode} flow: {visual['value']} {visual['unit']}"


def _assertions(text: str, rig: str) -> list[tuple[bool, str, str]]:
    if "|" in text or "\t" in text:
        heading = re.match(rf"{re.escape(rig)} *工位的?(两档)?流量如下: *\r?\n", text)
        if heading:
            text = text[heading.end():].lstrip(" \r\n")
        values = _table_readings(text.splitlines(), rig) if text else []
        if heading and heading[1] and sorted(mode for _, mode, _ in values) != ["BOOST", "ECO"]:
            return []
        if heading:
            return [(True, mode, number) for _, mode, number in values]
        return values
    lines = [_display_line(_visual_line(line)) for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"[。.]$", "", text).rstrip()
    if len(lines) == 1 and (pair := _PAIR.fullmatch(text)):
        first, last, before, a, b, after = pair.groups()
        if first != last and (before or after):
            return [(False, first.upper(), a), (False, last.upper(), b)]
        return []

    # Shared inline units bind only to an immediately following value, never across lines.
    statement = re.compile(
        rf"(?:(?:工位(?:名称)?\s*[:=]?\s*)?(?P<rig>{re.escape(rig)})(?![a-z])\s*(?:工位)?"
        rf"\s*(?:的流量|的)?\s*[,、:]?\s*)?"
        rf"(?:(?:the |在|档位\s*[:=]?)?\s*(?P<mode>{_ECO}|{_BOOST})\s*(?:[档挡]位?|模式|mode\b)?"
        rf"\s*(?:下|时)?\s*[,、:]?\s*(?:的)?)?\s*"
        rf"(?:(?P<header>{_UNIT_HEAD})|{_FLOW})?\s*{_EQUAL}?\s*"
        rf"(?P<number>{_DECIMAL})\s*(?P<unit>(?:, *单位 *[:=] *)?L/min)?"
    )

    def parse(piece):
        match = statement.fullmatch(piece.strip())
        if not match or bool(match["header"]) == bool(match["unit"]):
            return None
        label = match["mode"]
        mode = "ECO" if label in ("eco", "节能", "经济") else "BOOST" if label else ""
        return bool(match["rig"]), mode, match["number"]

    # An immediate parenthesis or explicit parallel restatement shares the first claim's scope.
    if len(lines) == 1 and (pair := re.fullmatch(
            rf"(.+?L/min)\s*(?:\(([^()]+)\)|,\s*((?:{_EQUIVALENT}|{_FLOW}\s*{_EQUAL}).+))", text)):
        first = parse(pair[1])
        second = parse(re.sub(rf"^{_EQUIVALENT}\s*", "", (pair[2] or pair[3]).strip()))
        if first and second and first[1] in ("", "ECO") and second[1] in ("", "ECO"):
            return [first, second]
        return []

    # Split only after a complete clause, never on the point in a decimal number.
    parts = re.split(r"(?:[。;]|\.(?![0-9])) *\n?|\n|(?<=L/min) *[,、]", text)
    values = []
    for piece in parts:
        value = parse(piece)
        if not value:
            return []
        values.append(value)
    if len(values) == 1 or len(values) == 2 and {item[1] for item in values} == {"ECO", "BOOST"}:
        return values
    return values if all(subject and mode for subject, mode, _ in values) else []


def reading(response: object, expected: str, contrast: str = "", *, rig: str,
            expected_source: Literal["knowledge", "official"]) -> dict:
    """Check the complete assertion left by source verification. Never report its contents."""
    valid_numbers = isinstance(response, str) and numeric_positions(response)
    previous = assess(response, expected, contrast, rig=rig)
    result = {**previous, "explicit": False}
    if previous["answerStatus"] in ("missing", "unsafe", "wrongSubject"):
        return result
    if not valid_numbers:
        return {**result, "answerStatus": "unverifiedClaim", "answerMatched": False}
    body = re.sub(r"`([^`\r\n]+)`", lambda m: f" {m[1]} " if inline_rate(m[1]) else m[0], response)
    text = unicodedata.normalize("NFKC", body).casefold().strip()
    # Only an official answer has a URL, already checked against the returned page.
    origin = {"knowledge": r"(?:后台)?录入", "official": "官网"}[expected_source]
    if expected_source == "knowledge":
        text, noted = re.subn(rf"(?:\({_SOURCE_NOTE}\)|\n{_SOURCE_NOTE}|\(来自后台录入资料\)[。.])$", "", text)
        if noted:
            text = text.rstrip()
        else:
            text = re.sub(r"^据资料\s*\[\d+\]\s*,\s*", "", text)
            text = re.sub(r"\(来源:\s*(?:录入资料|(?:资料库)?第\s*\d+\s*段)\)$", "", text).rstrip()
    source = rf"(?:{origin}|资料库)?(?:文档|资料|说明书|原件)"
    text = re.sub(rf"^(?:根据|依据|据){source}\s*[:,]\s*", "", text)
    values = _assertions(text, rig.casefold()) if text else []
    if not values:
        if previous["answerMatched"]:
            result.update(answerStatus="unverifiedClaim", answerMatched=False)
        return result
    targets = {"ECO": expected}
    if contrast:
        targets["BOOST"] = contrast
    modes = [mode or "ECO" for _, mode, _ in values]
    result.pop("answerMode", None)
    result.update(explicit=any(subject and mode == "ECO" for subject, mode, _ in values), answerModes=modes)
    if "ECO" not in modes or any(mode not in targets for mode in modes):
        return {**result, "answerStatus": "wrongMode", "answerMatched": False}
    for mode, (_, _, number) in zip(modes, values, strict=True):
        if Decimal(number) != Decimal(_NUMBER.search(targets[mode])[0]):
            return {**result, "answerStatus": "wrongValue", "answerMatched": False, "answerMode": mode}
    return {**result, "answerStatus": "matched", "answerMatched": True}


_HEADER = re.compile(r"工位\t(?:档位|模式)\t流量\(([^()\t]+)\)")
_FIELDS = re.compile(r"工位 ([^\t]+)\t(?:档位|模式) (ECO|BOOST)\t流量\(([^()\t]+)\) (.+)", re.I)
_VISUAL_FLOW = re.compile(
    rf"(?P<rig>[^\s·:]+) (?:(?P<mode>eco|boost) · —|· (?P<condition>eco|boost))"
    rf" · {_FLOW}: (?P<value>{_DECIMAL}) (?P<unit>.+)", re.I,
)
_REVIEW = re.compile(
    r"^-\s+(?P<scope>[^()\d]+)\((?P<locator>PDF\s*第\s*\d+\s*页),\s*(?P<date>\d{4}-\d\d-\d\d) 核验\)\s+"
    r"(?:适用条件【(?P<condition>[^】]*)】\s*)?"
)
_INTRO = re.compile(
    r"^(?:[-*+•]\s+|\d{1,3}[.)、]\s+)?"
    r"(?:(?:根据|依据|据)(?:官网|后台录入|资料库)?(?:文档|资料|说明书|原件)\s*[:,]\s*)?"
)


def _claims(body: str):
    """Keep header provenance inside a single contiguous table of one result."""
    unit = ""
    for raw in body.splitlines():
        line = unicodedata.normalize("NFKC", raw).strip(" ")
        if header := _HEADER.fullmatch(line):
            value = header[1].casefold()
            unit = value if _RATE.fullmatch(value) else ""
            continue
        if unit:
            cells = line.split("\t")
            if (len(cells) == 3 and cells[0] and cells[1].casefold() in ("eco", "boost")
                    and _NUMBER.fullmatch(cells[2])):
                yield f"{cells[0]} {cells[1]} {cells[2]} {unit}", "table"
                continue
            unit = ""
        # The mode belongs either to the subject with an empty condition, or to the condition alone.
        visual = _visual_line(line)
        if visual != line and numeric_positions(raw):
            yield visual, "line"
            continue
        # The MCP table projection repeats the header and unit on each returned row.
        fields = _FIELDS.fullmatch(line)
        if fields and _RATE.fullmatch(fields[3].casefold()):
            yield f"{fields[1]} {fields[2]} {fields[4]}", "fields"
        else:
            # A condition or a mode in the scope is part of the claim, never discard it.
            header = _REVIEW.match(line)
            if header and not header["condition"] and not _MODE.search(header["scope"].casefold()):
                line = line[header.end():]
            yield line, "line"


def evidence_details(payload: object, rig: str, expected: str, contrast: str = "") -> dict:
    """Report only row shapes and decision counts, never a source line or query."""
    report = dict(matched=False, table=0, fields=0, line=0, eco=0, boost=0, rates=0, decisions={})
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (ValueError, RecursionError):
            return report
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not rig or not isinstance(rows, list):
        return report
    subject = re.compile(re.escape(rig) + r"\s*(?:工位\s*)?(?:的(?:流量)?\s*)?在?[\s:|,·-]*"
                         r"(?:eco(?![a-z])|(?:经济|节能)[档挡])", re.I)
    for row in rows:
        body = row.get("content") if isinstance(row, dict) else None
        if not isinstance(body, str):
            continue
        if any(invalid_numeric_lines(body, rig)):
            counts = report["decisions"]
            counts["unbound"] = counts.get("unbound", 0) + 1
            continue
        for claim, shape in _claims(body):
            if rig.casefold() not in claim.casefold():
                continue
            report[shape] += 1
            modes = [m[0] in ("eco", "经济", "节能") for m in _MODE.finditer(claim.casefold())]
            report["eco"] += sum(modes)
            report["boost"] += len(modes) - sum(modes)
            report["rates"] += len(_RATE.findall(claim.casefold()))
            if not any(modes):
                continue
            # Every possible ECO claim for this subject needs its own decision.
            # An unfamiliar prefix cannot make counterevidence disappear.
            claim = _INTRO.sub("", claim, count=1)
            status = "unbound"
            if " · " not in claim.partition(":")[0] and (match := subject.match(claim)):
                rest = claim[match.end():]
                first = _NUMBER.search(rest)
                if first and not re.search(r"[,;。！？.!?]|工位|\beco\b", rest[:first.start()], re.I):
                    value = f"{rig} ECO " + re.sub(r"^\s*·\s*", "", rest)
                    status = assess(value, expected, contrast, rig=rig)["answerStatus"]
            counts = report["decisions"]
            counts[status] = counts.get(status, 0) + 1
    report["matched"] = set(report["decisions"]) == {"matched"}
    return report


def evidence(payload: object, rig: str, expected: str, contrast: str = "") -> bool:
    """Require a complete fixture claim on one result row, never in a query, title or URL."""
    return evidence_details(payload, rig, expected, contrast)["matched"]
