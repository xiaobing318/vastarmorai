import json

import pytest

from tests.validation_report import Report, summary


def records(run):
    return [json.loads(line) for line in run.path.read_text(encoding="utf-8").splitlines()]


def test_validation_proof_rejects_private_payload_and_distinguishes_retries(tmp_path):
    folder = tmp_path / "验证 记录"
    attempt = Report(folder, "S0", "isolation", model="example-2.0")
    with pytest.raises(ValueError), attempt.recording():
        attempt.event("input", secret="not-for-report")
    repeat = Report(folder, "S0", "isolation", retry=attempt.run, digests={"preset": "f" * 64})
    with repeat.recording():
        repeat.event("checks", count=2, cleanup=True)
    assert "not-for-report" not in attempt.path.read_text()
    assert attempt.path != repeat.path and records(attempt)[-1]["step"] == "failed"
    assert records(repeat)[1]["retryOf"] == attempt.run and records(repeat)[-1]["step"] == "passed"
    page = summary(folder)
    assert attempt.run in page and repeat.run in page and "通过" in page and "失败" in page


def test_interrupted_validation_does_not_become_a_pass(tmp_path):
    with pytest.raises(ValueError):
        Report(tmp_path, "S0", "../private")
    run = Report(tmp_path, "S0", "recovery")
    with pytest.raises(KeyboardInterrupt), run.recording():
        run.event("pending")
        assert "未完成" in summary(tmp_path)
        raise KeyboardInterrupt()
    assert records(run)[-1]["step"] == "failed"
