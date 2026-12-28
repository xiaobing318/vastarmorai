"""Locate only intact Markdown rows within one independently readable text fragment."""

from functools import cache
import re

from vastarmorai_mcp_materials import evidence_projection, markdown_tables as tables

_EOL = re.compile(r"[\r\n]")


def _newlines(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


class Reader:
    def __init__(self, prefix: str):
        prefix = _newlines(prefix)
        self.number = 1 + prefix.count("\n")
        self.indented = len(prefix.rsplit("\n", 1)[-1]) >= 4
        self.fence = ""
        self.continued = False
        self.line_end = 0

    def split_row(self, text, index):
        """A file containing a table may also contain ordinary long paragraphs."""
        if index >= len(text) or text[index - 1] in "\r\n":
            return False
        if index > self.line_end:
            left = max(text.rfind(c, self.line_end, index) for c in "\r\n") + 1
            end = _EOL.search(text, index)
            self.line_end = end.start() if end else len(text)
            self.has_pipe = "|" in text[left:self.line_end]
        return self.has_pipe

    def rows(self, text, cut_before, cut_after):
        lines = text.splitlines(keepends=True)
        rows = []
        start = 0
        heading = None
        active = self.continued
        for i, raw in enumerate(lines):
            line = raw.rstrip("\r\n")
            end = start + len(raw)
            number = self.number
            self.number += int(not (cut_after and i == len(lines) - 1))
            if self.indented or line.startswith(("    ", "\t")):
                self.indented = False
                active = False
                heading = None
            elif self.fence:
                if line.lstrip().startswith(self.fence) and not line.strip().strip(self.fence[0]):
                    self.fence = ""
            elif marker := re.match(r" {0,3}(`{3,}|~{3,})", line):
                self.fence = marker[1]
                active = False
                heading = None
            elif "|" not in line:
                active = False
                heading = None
            elif (i == 0 and cut_before) or (i + 1 == len(lines) and cut_after):
                active = True
            elif i + 2 < len(lines) and tables.divider(lines[i + 1].rstrip("\r\n")) and "|" in lines[i + 2]:
                if active:
                    # A second rule without a block boundary cannot promote the previous data row.
                    heading = None
                    rows.append((number, start, start + len(line), None))
                else:
                    active = True
                    heading = (start, end + len(lines[i + 1]))
            elif not active and (tables.divider(line) or line.strip().startswith("|") and line.strip().endswith("|")):
                active = True
                rows.append((number, start, start + len(line), None))
            elif active and (not heading or start >= heading[1]):
                rows.append((number, start, start + len(line), heading))
            start = end
        self.continued = active
        return rows


def passages(fragment, complete, omitted, prose, limit):
    text = fragment["text"]
    start = omitted[0][1] if omitted and not omitted[0][0] else 0
    stop = start + len(complete)
    # Cap repeated headings at one extra fragment. Dense, wide tables cannot amplify a file without bound.
    remaining = limit
    for number, left, right, heading in fragment["markdownRows"]:
        if not start <= left < right <= stop:
            continue
        begin = heading[0] if heading and heading[1] == left else left
        yield from ((fact, 0, False) for fact in prose(text[start:begin]))
        line = text[left:right]
        prefix = _newlines(text[slice(*heading)]) if heading else ""
        value = prefix + line
        if not prefix or len(prefix) > remaining or not tables.row(value):
            yield line, number, True
        else:
            remaining -= len(prefix)
            yield value, number, False
        start = right
    yield from ((fact, 0, False) for fact in prose(text[start:stop]))


def same_literal(part, index, value, row):
    values = part.get("candidates", ())
    rows = part.get("rows", ())
    return index < len(values) and values[index] == value and (rows[index] if rows else 0) == row


def previous_passages(part, original, current, *, positional):
    """A legacy multi-row passage cannot return as a model proposal or transfer a grant to new rows."""
    rejected = dict.fromkeys(part.get("rejected", ()))
    for i, proof in evidence_projection.decisions(part, original).items():
        # Only an original passage can be recovered by its position in the sealed source.
        if positional and i < part.get("literalCount", 0):
            continue
        if proof.get("manual") == "rejected" and not same_literal(current, i, part["candidates"][i], 0):
            rejected[part["candidates"][i]] = None
    return dict(part, pending=[], approved=[], automatic=[], rejected=list(rejected))


def _overlap(text, rejected):
    """Index both layouts on the old sentence stream. Each repeated header points to its own data line."""
    from ..knowledge_understand import _passages

    lines, bounds, starts = [], {}, {}
    offset, current = 0, 1
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        starts[offset] = current
        offset += len(line)
        if normalized := "\n".join(_passages(line)):
            lines.append(normalized)
            bounds[number] = current, current + len(normalized)
            current += len(normalized) + 1
    source = "\n" + "\n".join(lines) + "\n"
    blocked = bytearray(len(source))
    rows = {}
    headings = {}
    for number, start, end, heading in Reader("").rows(text, False, False):
        if heading and number in bounds:
            prefix = _newlines(text[slice(*heading)])
            value = prefix + text[start:end]
            rows.setdefault(value, []).append(bounds[number])
            headings.setdefault(heading, []).append(bounds[number])

    def spans(value):
        if value in rows:
            yield from rows[value]
            return
        phrase = "\n" + "\n".join(_passages(value)) + "\n"
        offset = 0
        while (start := source.find(phrase, offset)) >= 0:
            offset = start + len(phrase) - 1
            yield start + 1, offset

    endings = set()
    for value in rejected:
        for start, end in spans(value):
            blocked[start:end] = b"\1" * (end - start)
            endings.add(end)
    for (begin, end), group in headings.items():
        # A paragraph may include prose and the title, but stop before any of its data rows.
        # A rejection which includes specific rows remains limited to those rows.
        if any(i in endings for i in range(starts[begin] + 1, starts[end])):
            for left, right in group:
                blocked[left:right] = b"\1" * (right - left)

    @cache
    def matches(value):
        return any(any(blocked[start:end]) for start, end in spans(value))

    return matches


def retain_vetoes(part, decisions, overlaps=None):
    """Hold re-segmented literals and any automatic proposal which used a withdrawn witness."""
    candidates = part.get("candidates", ())
    rejected = set(part.get("rejected", ()))
    direct = {i for i, value in enumerate(candidates) if value in rejected}
    direct.update(p["index"] for p in part.get("proofs", ()) if p["kind"] == "fact" and p.get("manual") == "rejected")
    rejected.difference_update(candidates)
    if not candidates or not (direct or rejected or overlaps):
        return False
    affected = _overlap(part["text"], rejected) if rejected else None
    signature = evidence_projection.digest(sorted(rejected))
    witnesses = part.get("witnesses", {}).get("fact", ())
    changed = False
    keep = []
    for proof in part.get("proofs", ()):
        keep.append(proof)
        if proof["kind"] != "fact" or proof["index"] in direct:
            continue
        number = proof["evidence"]
        value = candidates[proof["index"]]
        if number in direct and proof["index"] >= part.get("literalCount", 0):
            hold = evidence_projection.digest([number, candidates[number]])
        elif affected and (affected(value) or 0 <= number < len(witnesses) and affected(witnesses[number])):
            hold = signature
        elif overlaps and (overlaps.get(proof["index"]) or overlaps.get(number)):
            hold = overlaps.get(proof["index"]) or overlaps[number]
        else:
            continue
        if proof.get("markdownHold") == hold and (proof.get("withheld") or proof.get("manual")):
            continue
        if proof["stage"] == "manual":
            # A superseded manual grant has no independent evidence. A new reading must supply it.
            keep.pop()
        else:
            proof.pop("manual", None)
            proof.update(withheld=True, markdownHold=hold)
        decisions[value] = "与原件中已拒绝或撤销的段落重叠，请人工核对"
        changed = True
    if changed:
        part["proofs"] = keep
    return changed
