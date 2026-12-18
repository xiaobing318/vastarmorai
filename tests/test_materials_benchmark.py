"""Keep installed MCP regressions visible independently of the in-memory ranking test."""
from dataclasses import replace

import pytest

from tests.materials_benchmark import Measurement, Sample, compare
from tests.retrieval_benchmark import questions


def _results(*, mixed: bool) -> Measurement:
    rows = []
    for holdout in (False, True):
        for case in questions(holdout=holdout):
            if case.group == "withdrawn":
                continue
            hit = case.evidence != "-" and (mixed or case.group != "natural")
            rows.append(Sample(case, holdout, 1 if hit else None, frozenset(), 50 if mixed else 10))
    return Measurement("frozen", tuple(rows))


def test_installed_comparison_enforces_each_population_and_latency():
    before, after = _results(mixed=False), _results(mixed=True)
    assert compare(before, after) == 0
    for regression in (
        lambda row: replace(row, rank=None) if row.holdout else row,
        lambda row: replace(row, rank=2) if row.case.group == "driver" else row,
        lambda row: replace(row, returned=frozenset({"unsupported"})) if row.case.group == "absent" else row,
        lambda row: replace(row, ms=311),
    ):
        assert compare(before, replace(after, samples=tuple(map(regression, after.samples)))) == 1
    with pytest.raises(ValueError, match="different evidence"):
        compare(before, replace(after, corpus="other"))
    with pytest.raises(ValueError, match="Incomplete"):
        compare(replace(before, samples=before.samples[:-1]), replace(after, samples=after.samples[:-1]))
