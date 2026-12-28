"""Independent, location-bound labels shared by synthetic scoring and direct comparisons.

Use only a fixture's annotated row, caption or object count. No private deployment,
model call, inferred prompt or generated summary participates in the expected answer.
"""
from decimal import Decimal, InvalidOperation
import re

from tests.scenario_fixtures import Fact
from vastarmorai_mcp_materials import knowledge_metrics
from vastarmorai_service_manager.materials_sync import knowledge_understand


def measurement(value) -> Decimal:
    """Compare finite readings exactly, keeping labels and units outside the conversion."""
    if isinstance(value, knowledge_understand._Number):
        value = value.text
    elif type(value) is int:
        value = str(value)
    if not isinstance(value, str) or len(value) > 512 or not knowledge_metrics.READING_NUMBER.fullmatch(value):
        raise ValueError("Invalid measurement")
    try:
        number = Decimal(value.replace("−", "-"))
    except InvalidOperation:
        raise ValueError("Invalid measurement") from None
    if not number.is_finite():
        raise ValueError("Invalid measurement")
    return number


def labelled_reading(fact: Fact) -> dict | None:
    """Use an explicit labelled row or caption only. Never infer labels from a question."""
    answer = fact.answer.split()
    if len(answer) != 2:
        return None
    value, unit = answer
    lines = fact.original.splitlines()
    if len(lines) > 1 and len(header := lines[0].split(" / ")) == 2 and all(header):
        subject, label = header
        try:
            target = measurement(value)
            shown, _, caption_unit = lines[1].partition(" ")
            if len(lines) == 2 and caption_unit == unit and measurement(shown) == target:
                return dict(subject=subject, condition=label, value=shown, unit=unit)
            rows = [line.rpartition(" ") for line in lines[1:]]
            matches = [(name, number) for name, _, number in rows if name and measurement(number) == target]
        except ValueError:
            return None
        if label == unit and len(matches) == 1 and len({name for name, _, _ in rows}) == len(rows):
            condition, shown = matches[0]
            return dict(subject=subject, condition=condition, value=shown, unit=unit)
    if unit == "个" and re.fullmatch("[1-9][0-9]?", value):
        nouns = re.findall(r"(?<![0-9.])" + value + r"\s*个([一-鿿]{1,14})(?=$|[，、。])", fact.visual)
        if len(nouns) == 1:
            return dict(subject=nouns[0], relation="数量", value=value, reference="")
    return None


def labelled_visual(fact: Fact, value) -> bool | None:
    """Match an independently labelled fixture to a complete public observation or reading.

    Never infer a subject from the prompt, a neighbouring frame or a bare number.
    Text keeps the positional, verbatim test below. Unknown visual claims remain open.
    """
    if not fact.visual:
        return None
    if not isinstance(value, str) or not (row := labelled_reading(fact)):
        return False
    if "relation" in row:
        count = int(row["value"])
        tens, ones = divmod(count, 10)
        digits = "零一二三四五六七八九"
        quantity = ((digits[tens] if tens > 1 else "") + ("十" if tens else "")
                    + (digits[ones] if ones else ""))
        if count == 2:
            quantity = "两"
        return value == f"图中可见{quantity}个{row['subject']}"
    label = f"{row['subject']} · {row['condition']} · —: "
    raw, separator, unit = value.removeprefix(label).partition(" ")
    if not value.startswith(label) or not separator or unit != row["unit"]:
        return False
    try:
        return measurement(raw) == measurement(row["value"])
    except ValueError:
        return False
