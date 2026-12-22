"""Keep calibration and eligibility independent of machine timing and live web access."""

from tests.materials_sync_matrix import MAIN, _ranking


def test_thresholds_apply_per_scene_and_rank_on_the_four_main_site_times():
    times = {scene: dict(A=10, B=1, C=8, D=6, E=7, F=5, G=4) for scene in MAIN}
    times["wechat"] = dict(A=10, B=1, C=8.5, D=8.5, E=1, F=8.5, G=8.5)
    times["slow-assets"] = dict(A=10, B=1, C=1, D=12, E=1, F=1, G=12)
    assert _ranking(times) == {
        "balanced": [("D", 24), ("E", 28)],
        "performance": [("G", 16), ("F", 20)],
    }
    # A good total cannot compensate for missing either individual threshold.
    times["warm-check"]["D"] = 8.01
    times["wechat"]["G"] = 8.51
    assert _ranking(times) == {
        "balanced": [("E", 28), ("C", 32)],
        "performance": [("F", 20)],
    }


def test_five_percent_tie_favors_lower_concurrency():
    times = {scene: dict(A=100, B=100, C=60, D=42, E=40, F=42.01, G=40) for scene in (*MAIN, "wechat")}
    assert _ranking(times) == {
        "balanced": [("D", 168), ("E", 160)],
        "performance": [("G", 160), ("F", 4 * 42.01)],
    }
