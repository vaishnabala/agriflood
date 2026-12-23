import numpy as np
import pytest

from agriflood.monitoring.drift import drift_flags, flood_fraction_ok, scene_stats

REF = {"p5": -19.0, "p50": -9.0, "p95": -4.8, "n": 1.0}


def test_scene_stats_ignores_nan() -> None:
    a = np.array([-10.0, np.nan, -20.0, -5.0])
    s = scene_stats(a)
    assert s["n"] == 3.0 and s["p50"] == -10.0


def test_scene_stats_all_nan_raises() -> None:
    with pytest.raises(ValueError):
        scene_stats(np.array([np.nan]))


def test_drift_flags() -> None:
    assert drift_flags(dict(REF), REF) == []
    shifted = {**REF, "p50": -5.0}
    assert drift_flags(shifted, REF) == ["median_shift"]
    narrow = {"p5": -12.0, "p50": -9.0, "p95": -7.0, "n": 1.0}
    assert drift_flags(narrow, REF) == ["spread_change"]


def test_flood_fraction_bounds() -> None:
    assert flood_fraction_ok(10, 100)
    assert not flood_fraction_ok(90, 100)
    assert not flood_fraction_ok(0, 0)
