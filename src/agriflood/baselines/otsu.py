"""Otsu thresholding for water on SAR backscatter (dB) and fixed thresholds for optical indices."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from agriflood.preprocess.s1 import db_to_linear, lee_filter, linear_to_db

FloatArr = npt.NDArray[np.floating[Any]]


def otsu_threshold(values: FloatArr, bins: int = 512) -> float:
    """Threshold maximising between-class variance of the finite values."""
    v = values[np.isfinite(values)]
    if v.size < 2 or v.min() == v.max():
        raise ValueError("need at least two distinct finite values")
    hist, edges = np.histogram(v, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centres)
    with np.errstate(invalid="ignore", divide="ignore"):
        between = w0 * w1 * (s0 / w0 - (s0[-1] - s0) / w1) ** 2
    between = np.nan_to_num(between)
    # Empty bins between two modes give a plateau of equal scores: take its middle.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    return float(edges[int(best[len(best) // 2]) + 1])


def despeckle_db(db: FloatArr, size: int, enl: float = 4.4) -> FloatArr:
    """Lee filter in linear power, returned in dB (size 0 = unchanged)."""
    if size <= 0:
        return db
    out: FloatArr = linear_to_db(lee_filter(db_to_linear(db), size=size, enl=enl))
    return out


def chip_threshold(
    db: FloatArr, bounds: tuple[float, float], fallback: float
) -> tuple[float, bool]:
    """Per-chip Otsu; falls back to ``fallback`` when the result is outside the water range
    (a chip with no water has one mode, and Otsu then splits land from land)."""
    try:
        t = otsu_threshold(db)
    except ValueError:
        return fallback, False
    return (t, True) if bounds[0] <= t <= bounds[1] else (fallback, False)


def best_global_threshold(
    water_hist: npt.NDArray[np.int64], land_hist: npt.NDArray[np.int64], edges: FloatArr
) -> float:
    """Threshold ``t`` (water = value < t) with the highest pooled IoU, from histograms."""
    tp = np.cumsum(water_hist).astype(np.float64)
    fp = np.cumsum(land_hist).astype(np.float64)
    union = water_hist.sum() + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, 0.0)
    return float(edges[int(np.argmax(iou)) + 1])
