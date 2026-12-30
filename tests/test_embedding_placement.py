"""Embedding GPU admission uses verified tools, fixed estimates and live per-card margins."""

from concurrent.futures import CancelledError
from dataclasses import replace
import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vastarmorai_service_manager.materials_sync import embedding_placement as placement

MIB = 1024 * 1024
MAIN = "version = 1\n[primary]\nfit = on\nfit-target = 2048 # per card\n"
CARDS = ("ROCm0", "ROCm1")
PCI = ("0000:e3:00.0", "0000:03:00.0")


@pytest.fixture
def system(tmp_path, monkeypatch):
    for name in ("FIT_TARGET", "FIT", "DEVICE", "RPC"):
        monkeypatch.delenv("LLAMA_ARG_" + name, raising=False)
    monkeypatch.setattr(placement, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(placement, "external_config", lambda env: False)
    main = tmp_path / "models.ini"
    main.write_text(MAIN, encoding="utf-8")
    config = SimpleNamespace(executable=tmp_path / "llama-server",
                             raw={"embeddingServer": {"device": "gpu"}, "llamaServer": {"arguments": []}})
    preset = SimpleNamespace(model=tmp_path / "local model.gguf", projection_files=(),
                             options={"parallel": "8", "ctx-size": "32768", "batch-size": "256", "ubatch-size": "512"})
    cards = CARDS, PCI, (32000 * MIB,) * 2, "driver", "fingerprint"
    free = {PCI[0]: 4000, PCI[1]: 5000}
    resources = placement.resources
    monkeypatch.setattr(resources, "_version", Mock(return_value="build"))
    monkeypatch.setattr(resources, "_cards", Mock(return_value=cards))
    monkeypatch.setattr(resources, "_card_fingerprint", Mock(return_value="fingerprint"))
    monkeypatch.setattr(resources, "_memory", lambda bus, total: free[bus] * MIB)
    calls = []

    def run(argv, cancelled):
        assert not cancelled()
        tool, offline, *args = argv
        assert tool == str(tmp_path / "llama-fit-params") and offline == "--offline"
        options = dict(zip(args[::2], args[1::2], strict=True))
        assert all(options["--" + k] == v for k, v in preset.options.items())
        assert options["--model"] == str(preset.model)
        assert {"--mmproj", "--kv-unified", "--embedding"}.isdisjoint(options)
        calls.append(options)
        if "--fit-print" not in options:
            assert options["--n-gpu-layers"] == "auto"
            return fixture.fit(options) if callable(fixture.fit) else fixture.fit
        assert options["--fit-print"] == "on"
        assert "--tensor-split" in options
        devices = options["--device"].split(",")
        assert options["--split-mode"] == ("layer" if len(devices) > 1 else "none")
        if options["--n-gpu-layers"] == "all":
            if len(devices) == 1:
                return f"{devices[0]} {fixture.single} 0 0\nHost 1 2 3"
            rows = fixture.full
        else:
            rows = fixture.fixed
        return rows(options) if callable(rows) else rows

    monkeypatch.setattr(resources, "_run", run)
    fixture = SimpleNamespace(config=config, preset=preset, main=main, calls=calls, free=free, single=10000,
                              full="ROCm0 5000 10 20\nROCm1 5000 11 15\nHost 10 2 1",
                              fit="-c 32768 -ngl 5 -ts 3,2\n", fixed="ROCm0 900 10 20\nROCm1 1300 11 15\nHost 10 2 1")
    return fixture


def choose(system, **kwargs):
    return placement.choose_device(system.config, system.preset, lambda: False, main_preset=system.main,
                                   workers={"primary"}, **kwargs)


def test_static_gpu_support_does_not_probe_devices(system):
    executable = system.config.executable
    assert placement.supports_gpu(executable)
    assert not placement.supports_gpu(executable.relative_to(executable.parent))
    assert not placement.supports_gpu(executable.with_name("other"))
    placement.sys.platform = "win32"
    assert not placement.supports_gpu(executable)
    with pytest.raises(ValueError, match="ROCm"):
        choose(system)
    placement.resources._version.assert_not_called()


def test_snapshot_and_cli_override_use_visible_device_order(system):
    system.main.write_text(MAIN + "[other]\nfit = on\nfit-target = 3072/1024\n")
    names = ["primary", "other"]
    assert placement.main_targets(system.main, [], names, 2) == (3072, 2048)
    assert placement.main_targets(system.main, ["--api-key", "--fit-target=0"], names, 2) == (3072, 2048)
    assert placement.main_targets(system.main, ["--tags", "--fit-target=0"], names, 2) == (3072, 2048)
    for args in (["--fit-target", "4096"], ["--fit_target", "4096"], ["-fitt", "4096"]):
        assert placement.main_targets(system.main, args, names, 2) == (4096, 4096)
    system.config.raw["llamaServer"]["arguments"] = ["--fit-target", "3072,2048"]
    system.free[PCI[0]] = 4956
    result = choose(system)
    assert result.targets == (3072, 2048)
    assert result.devices == CARDS[::-1] and result.pci == PCI
    assert [c["--fit-target"] for c in system.calls if "--fit-target" in c] == ["2883,3907"]


@pytest.mark.parametrize("args", [["--fit-target"], ["-fitt", "x"], ["--fit-target", "1,2,3"],
                                  ["--fit-target=4096"], ["--fit-target", "2048", "-fitt", "3072"],
                                  ["--device", "ROCm1"], ["--unknown", "--fit-target", "0"]])
def test_ambiguous_overrides_are_rejected_before_fitting(system, args):
    system.config.raw["llamaServer"]["arguments"] = args
    with pytest.raises(ValueError):
        choose(system)
    assert not system.calls


def test_missing_or_changed_main_generation_is_not_assumed(system, monkeypatch):
    for extra in ("[primary]\n", "dev = ROCm0", "LLAMA_ARG_FIT_TARGET = 1", "fit-target = 2"):
        system.main.write_text(MAIN + extra)
        with pytest.raises(ValueError):
            choose(system)
    system.main.write_text(MAIN.replace("primary", "unloaded"))
    with pytest.raises(ValueError):
        choose(system)
    system.main.write_text(MAIN)
    monkeypatch.setenv("LLAMA_ARG_FIT_TARGET", "4096")
    with pytest.raises(ValueError):
        choose(system)
    assert not system.calls


def test_full_single_with_separate_projector_then_cpu_projection_on_retry(system, tmp_path):
    # Sum the projection shards before rounding. Exactly 2 MiB, with a 1536 MiB guard.
    for i, size in enumerate((MIB // 2, 3 * MIB // 2)):
        shard = tmp_path / str(i)
        with shard.open("wb") as stream:
            stream.truncate(size)
        system.preset.projection_files += (shard,)
    system.free[PCI[0]] = 2048 + 1536 + 2 + 3
    system.single = 5000 - 2048 - 832 - 3
    result = choose(system)
    assert result.devices == ("ROCm1",) and result.projector == "ROCm0"
    assert result.launch_mib == (2048 + 1536 + 2 + 3, 5000)
    placement.check_launch(result)
    assert result.ini_options() == {
        "fit": "off", "device": "ROCm1", "n-gpu-layers": "all", "split-mode": "none", "tensor-split": "1",
        "mmproj-device": "ROCm0", "mmproj-offload": "true", "op-offload": "true", "kv-offload": "true",
    }
    retry = choose(system, previous=result)
    assert retry.projector is None and retry.ini_options()["mmproj-offload"] == "false"
    assert 0 < retry.remaining_seconds <= result.remaining_seconds <= 60
    system.free[PCI[0]] -= 1
    system.fixed = system.fixed.replace("1300", "2000")
    assert choose(system).projector is None


def test_multicard_fit_is_recomputed_with_exact_parameters(system):
    result = choose(system)
    assert result.layers == 5 and result.split == (3, 2)
    assert result.ini_options()["device"] == "ROCm1,ROCm0"
    assert [(c["--device"], c["--tensor-split"]) for c in system.calls if c.get("--split-mode") == "layer"
            and c["--n-gpu-layers"] == "all"] == [("ROCm1,ROCm0", "2117,1117"), ("ROCm0,ROCm1", "1117,2117")]
    fixed = system.calls[-1]
    for key in ("split-mode", "device", "n-gpu-layers", "tensor-split"):
        assert fixed["--" + key] == result.ini_options()[key]
    system.fixed = system.fixed.replace("900", "2200")
    with pytest.raises(placement.NoOffload, match="没有可安全"):
        choose(system)


def test_positive_native_count_can_still_fit_all_layers_on_two_cards(system):
    system.full = system.fixed
    result = choose(system)
    assert result.layers == -1 and result.split == (2117, 1117)
    assert result.devices == CARDS[::-1] and result.projector is None
    assert [c["--n-gpu-layers"] for c in system.calls[-2:]] == ["auto", "all"]
    placement.check_launch(result)


@pytest.mark.parametrize("marker", ["5 -ts 3,2", "-1"])
def test_reversed_full_fit_after_moving_projection_to_cpu_preserves_physical_budgets(system, marker):
    system.main.write_text(MAIN.replace("2048", "3072,2048"))
    system.free[PCI[0]] = 5056
    system.preset.projection_files = (SimpleNamespace(stat=lambda: SimpleNamespace(st_size=MIB)),)
    system.single = 100
    previous = choose(system)
    assert previous.projector == "ROCm0"
    system.calls.clear()
    system.single = 10000
    system.fit = "-c 32768 -ngl " + marker

    def full(options):
        if options["--device"] == "ROCm1,ROCm0":
            assert options["--tensor-split"] == "2117,1149"
            return "ROCm1 1800 0 0\nROCm0 1900 0 0\nHost 1 0 0"
        assert options["--device"] == "ROCm0,ROCm1"
        assert options["--tensor-split"] == "1149,2117"
        return "ROCm1 2000 0 0\nROCm0 1100 0 0\nHost 1 0 0"

    system.full = full
    result = choose(system, previous=previous)
    assert result.layers == -1 and result.projector is None
    assert result.devices == CARDS and result.split == (1149, 2117)
    assert result.targets == (3072, 2048) and result.launch_mib == (5007, 4883)
    placement.check_launch(result)


def test_full_multicard_preserves_projection_and_budget(system, tmp_path):
    shard = tmp_path / "projection"
    shard.write_bytes(b"GGUF")
    system.preset.projection_files = (shard,)
    system.free[PCI[1]] = 5400
    system.fit = "-c 32768 -ngl -1"
    system.full = system.fixed
    result = choose(system)
    assert result.layers == -1 and result.projector == "ROCm1"
    assert system.calls[-2]["--fit-target"] == "3588,2883"
    assert system.calls[-1]["--tensor-split"] == "1812,1117"


def test_reverse_full_fit_keeps_gpu_projector_on_original_card(system):
    system.preset.projection_files = (SimpleNamespace(stat=lambda: SimpleNamespace(st_size=MIB)),)
    system.free[PCI[1]] = 5400
    system.fit = "-c 32768 -ngl -1"

    def full(options):
        if options["--device"] == "ROCm1,ROCm0":
            assert options["--tensor-split"] == "1812,1117"
            return system.fixed.replace("900", "2000")
        assert options["--tensor-split"] == "1117,1812"
        return system.fixed

    system.full = full
    result = choose(system)
    assert result.layers == -1 and result.projector == "ROCm1"
    assert result.devices == CARDS and result.split == (1117, 1812)
    assert result.launch_mib == (3813, 4914)
    assert [c["--fit-target"] for c in system.calls if "--fit-target" in c] == ["3588,2883"]
    placement.check_launch(result)


def test_t16_cpu_projection_requires_room_for_measured_non_projector_overhead(system):
    # With split 8239,6146 T16 measured only 3970 MiB free on the first card,
    # 797 MiB below the 12476 - 7709 MiB predicted by the full-layer estimate.
    system.main.write_text(MAIN.replace("2048", "4096"))
    system.free.update(zip(PCI, (12476, 11077), strict=True))
    system.full = "ROCm0 7709 0 0\nROCm1 5600 0 0\nHost 10 2 1"
    system.fit = "-c 32768 -ngl 35 -ts 18,17"
    system.fixed = system.full.replace("7709", "7400")
    result = choose(system)
    assert result.layers == 35 and result.projector is None
    assert result.launch_mib == (4096 + 832 + 3 + 7400, 4096 + 832 + 3 + 5600)
    placement.check_launch(result)


def test_recheck_output_layer_pressure_before_accepting_three_card_fit(system):
    # T11. The native full-fit marker has no split and the proportional split
    # exceeds the final card's budget even though there is ample total memory.
    pci = (*PCI, "0000:c3:00.0")
    placement.resources._cards.return_value = ((*CARDS, "ROCm2"), pci, (32000 * MIB,) * 3, "driver", "fingerprint")
    system.free.update(zip(pci, (11031, 9503, 12427), strict=True))
    system.preset.projection_files = (SimpleNamespace(stat=lambda: SimpleNamespace(st_size=1106 * MIB)),)
    system.single = 14436
    system.fit = "-c 32768 -ngl -1"

    def estimate(options):
        assert options["--device"] == "ROCm2,ROCm0,ROCm1"
        if options["--tensor-split"] == "7734,8148,6620":
            return "ROCm2 4784 1664 592\nROCm0 5152 1792 304\nROCm1 4499 1152 1251\nHost 1 0 0"
        assert options["--tensor-split"] == "8496,9159,6349"
        return "ROCm2 5152 1792 592\nROCm0 5152 1792 304\nROCm1 4131 1024 1251\nHost 1 0 0"

    system.full = estimate
    result = choose(system)
    assert result.projector == "ROCm2" and result.layers == -1
    assert result.ini_options()["tensor-split"] == system.calls[-1]["--tensor-split"] == "8496,9159,6349"


def test_lower_layer_retry_cannot_repeat_or_exhaust_shared_deadline(system):
    system.free[PCI[0]] = 4406
    result = choose(system)
    retry = choose(system, previous=result)
    assert retry.layers == result.layers - 1
    assert system.calls[-2]["--fit-target"] == "3395,3395"
    with pytest.raises(ValueError, match="时限"):
        choose(system, previous=replace(result, remaining_seconds=0))
    with pytest.raises(ValueError, match="变化"):
        choose(system, previous=replace(result, pci=PCI[::-1]))


@pytest.mark.parametrize("marker", ["-1", "-2", "all"])
def test_full_marker_over_sysfs_budget_refits_and_checks_each_layer(system, marker):
    system.fit = lambda options: ("-c 32768 -ngl " + marker if options["--fit-target"] == "2883,2883"
                                  else "-c 32768 -ngl 5 -ts 3,2")
    fixed = system.fixed
    system.fixed = lambda options: (fixed if options["--n-gpu-layers"] == "4"
                                    else fixed.replace("900", "4500"))
    result = choose(system)
    assert result.layers == 4 and result.split == (3, 2)
    assert [c["--fit-target"] for c in system.calls if "--fit-target" in c] == ["2883,2883", "3139,3139"]
    assert [c["--n-gpu-layers"] for c in system.calls[-2:]] == ["5", "4"]
    assert result.launch_mib == (2883 + 930, 2883 + 1326)
    placement.check_launch(result)


@pytest.mark.parametrize("previous_full", [True, False])
def test_downgrade_refits_full_marker_without_repeating_full_load(system, previous_full):
    system.free[PCI[0]] = 4406
    if previous_full:
        system.fit = "-c 32768 -ngl -1"
        system.full = system.fixed.replace("1300", "1400")
    first = choose(system)
    assert first.layers == (-1 if previous_full else 5)
    system.calls.clear()
    system.fit = lambda options: ("-c 32768 -ngl -1" if options["--fit-target"] == "3395,3395"
                                  else "-c 32768 -ngl 5 -ts 3,2")
    result = choose(system, previous=first)
    assert result.layers == (5 if previous_full else 4)
    expected = ["auto", "auto", str(result.layers)] + (["all"] if previous_full else [])
    assert [c["--n-gpu-layers"] for c in system.calls] == expected
    assert result.remaining_seconds <= first.remaining_seconds
    placement.check_launch(result)


def test_downgrade_compares_numeric_candidate_at_its_final_split_and_skips_equivalent_full(system):
    system.free[PCI[0]] = 4406
    system.full = system.fixed
    first = choose(system)
    assert first.layers == -1
    system.calls.clear()

    def numeric(options):
        if options["--n-gpu-layers"] == "4":
            return system.full.replace("900", "600")
        if options["--tensor-split"] == "3,2":
            return "ROCm1 1000 0 0\nROCm0 1100 0 0\nHost 10 2 1"
        return system.full

    system.fixed = numeric
    result = choose(system, previous=first)
    assert result.layers == 4 and result.split == (3, 2)
    assert [(c["--n-gpu-layers"], c["--tensor-split"]) for c in system.calls if "--fit-print" in c] == [
        ("5", "3,2"), ("5", "4,1"), ("all", "4,1"), ("4", "3,2"), ("all", "3,2"),
    ]
    placement.check_launch(result)


def test_downgrade_rechecks_free_memory_after_full_comparison(system):
    system.free[PCI[0]] = 4406
    rows = system.full = system.fixed
    first = choose(system)

    def full(options):
        system.free[PCI[0]] = 4096
        return rows.replace("900", "1200")

    system.full = full
    system.fixed = lambda options: rows if options["--n-gpu-layers"] == "5" else rows.replace("900", "600")
    result = choose(system, previous=first)
    assert result.layers == 4
    placement.check_launch(result)


@pytest.mark.parametrize("downgrade", [False, True])
def test_additional_full_probes_share_the_deadline(system, monkeypatch, downgrade):
    system.free[PCI[0]] = 4406
    system.full = system.fixed
    previous = replace(choose(system), remaining_seconds=1) if downgrade else None
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(placement, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def full(options):
        if not downgrade and options["--device"] == "ROCm1,ROCm0":
            return system.fixed.replace("900", "5000")
        clock.now = 1 if downgrade else 60
        return system.fixed

    system.full = full
    with pytest.raises(ValueError, match="时限"):
        choose(system, previous=previous)


def test_repeated_full_markers_exhaust_bounded_probe_attempts(system):
    system.fit = "-c 32768 -ngl -2"
    with pytest.raises(placement.NoOffload, match="没有可安全"):
        choose(system)
    assert sum("--fit-target" in c for c in system.calls) == 6


def test_reduce_native_fit_until_both_cards_meet_the_actual_sysfs_budget(system):
    # T13. HIP suggested 16 layers, but the second card also carries desktop
    # allocations. Even a corrected split cannot fit 12 layers in this budget.
    system.free.update(zip(PCI, (7779, 6605), strict=True))
    system.fit = "-c 32768 -ngl 16 -ts 8,8"

    def estimate(options):
        count = int(options["--n-gpu-layers"])
        first, second = map(int, options["--tensor-split"].split(","))
        front = math.ceil(count * first / (first + second))
        tail = count - front - 1
        return (f"ROCm0 {front * 368} {front * 128} 672\n"
                f"ROCm1 {tail * 368 + 1187} {tail * 128} 1251\nHost 123 0 1")

    system.fixed = estimate
    result = choose(system)
    assert result.layers == 11
    assert result.ini_options()["tensor-split"] == system.calls[-1]["--tensor-split"]
    assert system.calls[-1]["--n-gpu-layers"] == "11"


def test_margin_check_includes_unused_cards_and_new_identity(system):
    system.single = 100
    result = choose(system)
    system.free[PCI[0]] = 2048
    result.check_margin()
    system.free[PCI[0]] = 2047
    for stage in ("加载完成", "预热前", "预热后"):
        with pytest.raises(placement.LowMargin, match=f"{stage}.*低于所需"):
            result.check_margin(stage)
    with pytest.raises(ValueError, match="主模型驻留"):
        choose(system)
    placement.resources._card_fingerprint.return_value = "changed"
    with pytest.raises(ValueError, match="身份"):
        result.check_margin()


@pytest.mark.parametrize("prelaunch", [True, False])
def test_distinguish_real_pressure_from_unconfirmed_memory_or_identity(system, monkeypatch, prelaunch):
    result = choose(system)
    assert result.devices == CARDS[::-1]
    # Include the exact model, context, compute and guard in physical device order.
    assert result.launch_mib == (2883 + 930, 2883 + 1326)
    check = placement.check_launch if prelaunch else placement.Placement.check_margin
    minimum = result.launch_mib if prelaunch else result.targets
    system.free.update(zip(PCI, minimum, strict=True))
    check(result)
    system.free[PCI[0]] -= 1
    with pytest.raises(placement.LowMargin, match="低于所需"):
        check(result)
    # An unreadable card cannot be treated as an invitation to retry with fewer layers.
    monkeypatch.setattr(placement.resources, "_memory", Mock(side_effect=[0, OSError()]))
    with pytest.raises(ValueError, match="无法读取") as error:
        check(result)
    assert type(error.value) is ValueError
    placement.resources._card_fingerprint.return_value = "changed"
    with pytest.raises(ValueError, match="身份") as error:
        check(result)
    assert type(error.value) is ValueError
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "changed")
    with pytest.raises(ValueError, match="可见设备") as error:
        check(result)
    assert type(error.value) is ValueError


def test_unused_card_keeps_only_main_reserve_before_worker_launch(system):
    system.single = 100
    result = choose(system)
    assert result.launch_mib == (2048, 2883 + 100)
    system.free.update(zip(PCI, result.launch_mib, strict=True))
    placement.check_launch(result)
    system.free[PCI[0]] -= 1
    with pytest.raises(placement.LowMargin):
        placement.check_launch(result)


@pytest.mark.parametrize(("fitted", "expected"), [
    ("-ngl -1", (-1, (7, 6, 4))), ("-ngl -2", (-1, (7, 6, 4))), ("-ngl all", (-1, (7, 6, 4))),
    ("-ngl 5", (5, (5, 0, 0))), ("-ngl 5 -ts 2,3", (5, (2, 3, 0))),
])
def test_normalize_fit(fitted, expected):
    assert placement._parse_fit("-c 32768 " + fitted, 32768, (7, 6, 4)) == expected


@pytest.mark.parametrize("fit", [
    "-c 8192 -ngl 3", "-c 32768 -ngl 0", "-c 32768 -ngl 2 -ot a=b", "-c 32768 -ngl 2 -ts 0,0",
    "-c 32768 -ngl 2 -ts -1,2", "-c 32768 -ngl 2 -ts NaN,1", "-c 32768 -ngl 2 -ts 1,1,0",
])
def test_never_forward_invalid_zero_or_unverifiable_fitted_options(system, fit):
    system.fit = fit
    with pytest.raises(ValueError):
        choose(system)
    assert "--fit-target" in system.calls[-1]


@pytest.mark.parametrize("bad", ["Host 1 2 3", "ROCm0 1 2 3\nROCm1 0 0 1", "ROCm0 0 0 1\nHost 1 2 3",
                                 "ROCm1 1 0 0\nHost 1 2 3", "ROCm0 -1 2 3\nHost 1 2 3", "ROCm0 2 ? 3",
                                 "ROCm0 1 2 3\nROCm0 4 5 6\nHost 1 2 3"])
def test_invalid_recomputation_rejected(system, bad):
    system.free[PCI[1]] = 2200
    system.fit = "-c 32768 -ngl 3"
    system.fixed = bad
    with pytest.raises(ValueError) as error:
        choose(system)
    assert type(error.value) is ValueError
    assert system.calls[-1]["--n-gpu-layers"] == "3"


def test_cpu_skips_hardware_and_gpu_rejects_mismatched_build(system):
    system.config.raw["embeddingServer"]["device"] = "cpu"
    assert choose(system) is None
    placement.resources._version.assert_not_called()
    system.config.raw["embeddingServer"]["device"] = "gpu"
    placement.resources._version.side_effect = ("server", "other")
    with pytest.raises(ValueError, match="版本"):
        choose(system)
    placement.resources._cards.assert_not_called()
    with pytest.raises(CancelledError):
        placement.choose_device(system.config, system.preset, lambda: True,
                                main_preset=system.main, workers={"primary"})


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux ROCm subprocess")
def test_probe_child_preserves_visibility_and_cleans_up_on_cancellation(monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", "key")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    code = "import os\nprint(os.environ.get('LLAMA_API_KEY'), os.environ['HIP_VISIBLE_DEVICES'])"
    probe = [sys.executable, "-B", "-c", code]
    assert placement.resources._run(probe, lambda: False).strip() == "None 1"
    with pytest.raises(CancelledError):
        placement.resources._run([sys.executable, "-B", "-c", "import time\ntime.sleep(60)"],
                                 Mock(side_effect=[False, True]))
