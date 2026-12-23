import pytest

from agriflood.analytics.reported import compare_to_report

ROWS = [
    {"name": "A", "flooded_cropland_ha": 100.0, "observed_frac": 0.9},
    {"name": "B", "flooded_cropland_ha": 50.0, "observed_frac": 0.05},
    {"name": "C", "flooded_cropland_ha": 999.0, "observed_frac": 1.0},
]


def test_ratio_and_partial_flag() -> None:
    out = compare_to_report(ROWS, ["A", "B"], 75.0)
    assert out["ours_flooded_cropland_ha"] == 150.0
    assert out["ratio_ours_to_reported"] == 2.0
    assert out["partially_observed"] == ["B"]


def test_unknown_district_and_bad_total() -> None:
    with pytest.raises(KeyError):
        compare_to_report(ROWS, ["Z"], 10.0)
    with pytest.raises(ValueError):
        compare_to_report(ROWS, ["A"], 0.0)
