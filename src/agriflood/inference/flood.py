"""SAR water -> flood classification on grid windows.

Classes: 0 dry, 1 flood (new water), 2 water already there (permanent or pre-flood), 255 unobserved.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[Any]
DRY, FLOOD, OTHER_WATER, UNOBSERVED = 0, 1, 2, 255


def classify(
    water_flood: list[Arr],
    observed_flood: list[Arr],
    water_pre: list[Arr],
    permanent: Arr,
    steep: Arr,
) -> Arr:
    """Combine passes: flooded if ANY flood-date pass sees water that is neither permanent,
    pre-existing, nor on steep ground (radar shadow / implausible)."""
    seen = np.logical_or.reduce(observed_flood)
    water = np.logical_or.reduce([w & o for w, o in zip(water_flood, observed_flood, strict=True)])
    before = np.zeros(seen.shape, bool)
    for w in water_pre:
        before |= w
    out = np.full(seen.shape, DRY, np.uint8)
    out[water & ~steep] = FLOOD
    out[water & (before | permanent)] = OTHER_WATER
    out[~seen] = UNOBSERVED
    return out


def water_score(vv_db: Arr, threshold_db: float, softness_db: float = 1.0) -> Arr:
    """Logistic score of (threshold - VV). A ranking aid, NOT a calibrated probability."""
    z = np.clip((threshold_db - vv_db) / softness_db, -30, 30)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float32)
