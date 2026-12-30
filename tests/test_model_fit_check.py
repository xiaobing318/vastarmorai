"""Verify the dual-card full-offload comparison without invoking native tools."""
import json
from types import SimpleNamespace

import pytest

from tests import model_fit_check as check


@pytest.fixture
def compare(tmp_path, monkeypatch):
    config = SimpleNamespace(executable=tmp_path / "llama-server")
    preset = SimpleNamespace(name="encoder", model=tmp_path / "private model.gguf",
                             options={"parallel": "8", "ctx-size": "32768", "batch-size": "256", "ubatch-size": "512"},
                             projection_files=(tmp_path / "part1", tmp_path / "part2"))
    for path in preset.projection_files:
        with path.open("wb") as stream:
            stream.truncate(1024 * 1024 + 1)
    placement = SimpleNamespace(pci=("0000:e3:00.0", "0000:c3:00.0"), targets=(2048, 3072))
    calls = set()

    def compare(reply, before=(5000, 6000), after=(5000, 6000)):
        def run(argv, cancelled):
            assert not cancelled()
            assert argv[:2] == [str(tmp_path / "llama-fit-params"), "--offline"]
            args = dict(zip(argv[2::2], argv[3::2], strict=True))
            assert all(args["--" + k] == v for k, v in preset.options.items())
            assert args["--model"] == str(preset.model)
            assert args["--fit-print"] == "on" and args["--n-gpu-layers"] == "all"
            devices = args["--device"]
            assert args["--split-mode"] == ("layer" if "," in devices else "none")
            key = (devices, args["--tensor-split"])
            assert key not in calls
            calls.add(key)
            return reply.get(key, "".join(f"{d} 10000 0 0\n" for d in devices.split(",")) + "Host 0 0 0")

        monkeypatch.setattr(check.vision_resources, "_run", run)
        return check.check_full(config, preset, placement, before, after)

    return compare


def test_only_reverse_full_fits_and_budgets_stay_in_hip_order(compare, capsys):
    assert compare({("ROCm1,ROCm0", "2093,2117"): "ROCm0 2044 50 23\nROCm1 2044 40 9\nHost 300 0 0"})
    output = capsys.readouterr().out
    assert "private model" not in output
    rows = json.loads(output)["candidates"]
    assert len(rows) == 12
    winner, = (row for row in rows if all(row["fits"]))
    assert winner["cards"] == [1, 0] and winner["projector"] is None
    assert winner["needMiB"] == [5000, 6000]
    singles = {row["projector"]: row["needMiB"] for row in rows if row["cards"] == [0]}
    assert singles == {None: [12883, 3072], 0: [13590, 3072], 1: [12883, 4614]}


def test_no_full_fit_when_short_by_one_mib(compare):
    assert not compare({("ROCm0", "1"): "ROCm0 2118 0 0\nHost 0 0 0"})


def test_drift_requires_a_common_full_candidate(compare):
    with pytest.raises(check.DriftError) as error:
        compare({("ROCm0", "1"): "ROCm0 2117 0 0\nHost 0 0 0", ("ROCm1", "1"): "ROCm1 2094 0 0\nHost 0 0 0"},
                after=(4999, 6001))
    assert error.value.pci == ("0000:e3:00.0", "0000:c3:00.0")


def test_damage_to_reserve_or_missing_estimate_cannot_be_retried_as_drift(compare):
    with pytest.raises(ValueError, match="余量不足"):
        compare({}, after=(5000, 3071))
    with pytest.raises(ValueError, match="无法验证"):
        compare({("ROCm0", "1"): "Host 1 0 0"})
