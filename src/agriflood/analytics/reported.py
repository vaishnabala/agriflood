"""Compare our flooded-cropland estimates with reported crop-area figures."""

from __future__ import annotations

from typing import Any


def compare_to_report(
    districts: list[dict[str, Any]],
    names: list[str],
    reported_ha: float,
    *,
    min_observed_pct: float = 80.0,
) -> dict[str, Any]:
    """Sum flooded cropland over `names` and compare with a reported state total.

    Districts below the coverage cut-off are kept in the sum but listed in
    `partially_observed`, so the ratio is read as a lower bound for them.
    """
    if reported_ha <= 0:
        raise ValueError("reported_ha must be positive")
    by_name = {d["name"]: d for d in districts}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"districts not in impact table: {missing}")
    chosen = [by_name[n] for n in names]
    ours = float(sum(d["flooded_cropland_ha"] for d in chosen))
    partial = [d["name"] for d in chosen if 100.0 * d.get("observed_frac", 1.0) < min_observed_pct]
    return {
        "districts": names,
        "ours_flooded_cropland_ha": round(ours, 1),
        "reported_state_total_ha": reported_ha,
        "ratio_ours_to_reported": round(ours / reported_ha, 2),
        "partially_observed": partial,
    }
