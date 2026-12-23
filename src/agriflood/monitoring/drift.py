"""Scene-level drift and output-sanity checks.

Input drift: per-scene backscatter percentiles against a training reference, flagged when the
median moves by more than `max_median_shift_db` or the spread (p95 - p5) changes by more than
`max_spread_ratio`. Output sanity: the flood fraction must lie inside configured bounds.
These checks flag a scene for review; they do not prove the model is wrong.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def scene_stats(db: NDArray[np.floating[Any]]) -> dict[str, float]:
    """Percentile summary of a dB backscatter array, ignoring NaN."""
    v = db[np.isfinite(db)]
    if v.size == 0:
        raise ValueError("no finite pixels")
    p5, p50, p95 = (float(x) for x in np.percentile(v, [5, 50, 95]))
    return {"p5": p5, "p50": p50, "p95": p95, "n": float(v.size)}


def drift_flags(
    scene: dict[str, float],
    reference: dict[str, float],
    *,
    max_median_shift_db: float = 3.0,
    max_spread_ratio: float = 0.5,
) -> list[str]:
    """Return the names of the checks that failed (empty list = no drift flag)."""
    flags = []
    if abs(scene["p50"] - reference["p50"]) > max_median_shift_db:
        flags.append("median_shift")
    ref_spread = reference["p95"] - reference["p5"]
    spread = scene["p95"] - scene["p5"]
    if ref_spread > 0 and abs(spread - ref_spread) / ref_spread > max_spread_ratio:
        flags.append("spread_change")
    return flags


def flood_fraction_ok(flooded_px: int, valid_px: int, lo: float = 0.0, hi: float = 0.6) -> bool:
    """True when the flooded share of valid pixels is inside [lo, hi]."""
    if valid_px <= 0:
        return False
    return lo <= flooded_px / valid_px <= hi
