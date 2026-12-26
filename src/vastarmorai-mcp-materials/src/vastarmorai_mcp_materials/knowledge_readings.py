"""Conservative comparison views. These never generate or approve a reading."""

import re

from . import knowledge_metrics as metrics


def comparison_sentence(line: str) -> str:
    if not isinstance(line, str) or any(ch in line for ch in "\r\n\t"):
        return ""
    text = line.strip()
    if text.endswith(("。", "!", "！")) or text.endswith(".") and not re.search(r"\.[A-Za-z]+\.$", text):
        text = text[:-1].rstrip()
    if any(ch in text for ch in "。!?！？;；") or re.search(r"\.\s", text):
        return ""
    return text


def comparison_parts(line: str) -> tuple[str, str, str, str, str] | None:
    """Tolerate colon spacing and one sentence terminator, retain field boundaries."""
    text = metrics.visual_key(comparison_sentence(line))
    if text.count(":") != 1:
        return None
    fields = metrics.reading_parts(text.replace(":", ": ", 1))
    if fields:
        subject, condition, metric, number, unit = fields
        return subject, condition, metric, number, unit
    return None


def unambiguous_metric(labels: tuple[str, ...]) -> bool:
    """Require all slots. A single or repeated final syllable can start a verb."""
    if not all(labels):
        return False
    word = labels[2].split()[-1]
    return len(word) > 1 and word[-1] not in word[:-1]


def terminal_value(line: str, *, anchored: bool = False) -> tuple[str, str, str] | None:
    """Return label, unit and number. A caller relaxing the word ending must verify a full anchor."""
    text = metrics.visual_key(comparison_sentence(line)).replace("＝", "=")
    label, link, reading = text.rpartition(":" if ":" in text else "=" if "=" in text else "为")
    if not link or not label or any(ch in label for ch in ":=<>!≤≥≠≈~±"):
        return None
    if link == "为" and not anchored and label[-1] in "行因以作视认称变改化华人分":
        return None
    label = label.rstrip()
    if not label or link == "=" and re.fullmatch(r"[A-Z]{1,3}[0-9]{1,7}", label):
        return None
    if label.endswith(("不", "非", "未", "无", "约", "近似", "大概", "大致", "大于", "小于", "至多", "至少")):
        return None
    reading = reading.strip()
    if not (number := metrics.READING_NUMBER.match(reading)):
        return None
    unit = reading[number.end():].strip()
    if unit and (unit[0] in "-+~–—至" or any(ch in unit for ch in ":=<>≤≥≠≈~±")):
        return None
    return label, unit, number[0]
