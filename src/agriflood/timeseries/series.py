"""Irregular observations -> regular composites -> gap filling, smoothing, phenology, change.

Arrays are (time, pixels) with NaN for missing.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.signal import savgol_filter

Arr = npt.NDArray[Any]


def period_index(dates: Sequence[dt.date], start: dt.date, end: dt.date, days: int) -> list[int]:
    """Composite number of each date, or -1 outside [start, end]."""
    return [(d - start).days // days if start <= d <= end else -1 for d in dates]


def composite(values: Arr, index: Sequence[int], n_periods: int, how: str = "max") -> Arr:
    """Per-period ``max`` (NDVI: clouds only lower it) or ``median`` (SAR) of observations."""
    reduce = {"max": np.fmax.reduce, "median": None}[how]
    out = np.full((n_periods, values.shape[1]), np.nan, np.float32)
    idx = np.asarray(index)
    for p in range(n_periods):
        block = values[idx == p]
        if len(block) == 0:
            continue
        if reduce is not None:
            out[p] = reduce(block, axis=0)
        else:
            seen = np.isfinite(block).any(axis=0)
            out[p, seen] = np.nanmedian(block[:, seen], axis=0)
    return out


def fill_gaps(y: Arr, max_gap: int) -> Arr:
    """Linear interpolation across runs of up to ``max_gap`` missing steps; no extrapolation."""
    t = y.shape[0]
    steps = np.arange(t)[:, None]
    finite = np.isfinite(y)
    prev = np.maximum.accumulate(np.where(finite, steps, -1), axis=0)
    nxt = np.minimum.accumulate(np.where(finite, steps, t)[::-1], axis=0)[::-1]
    fill = ~finite & (prev >= 0) & (nxt < t) & (nxt - prev - 1 <= max_gap)
    a = np.take_along_axis(y, np.clip(prev, 0, t - 1), axis=0)
    b = np.take_along_axis(y, np.clip(nxt, 0, t - 1), axis=0)
    w = (steps - prev) / np.maximum(nxt - prev, 1)
    out: Arr = np.where(fill, a + (b - a) * w, y).astype(np.float32)
    return out


def smooth(y: Arr, window: int, polyorder: int) -> Arr:
    """Savitzky-Golay over the longest all-finite stretch logic: pixels with any gap are
    smoothed on a temporarily filled copy, and the gaps are put back afterwards."""
    finite = np.isfinite(y)
    filled = fill_gaps(y, y.shape[0])
    edge = np.where(np.isfinite(filled), filled, np.nan)
    first = np.argmax(finite, axis=0)
    last = y.shape[0] - 1 - np.argmax(finite[::-1], axis=0)
    cols = np.arange(y.shape[1])
    steps = np.arange(y.shape[0])[:, None]
    edge = np.where(steps < first, y[first, cols], edge)
    edge = np.where(steps > last, y[last, cols], edge)
    edge = np.nan_to_num(edge)
    out = savgol_filter(edge, window_length=window, polyorder=polyorder, axis=0, mode="nearest")
    return np.asarray(np.where(finite, out, np.nan), dtype=np.float32)


def phenology(y: Arr, *, threshold: float = 0.5, min_amplitude: float = 0.2) -> dict[str, Arr]:
    """Start of season, peak and length (in composite steps) from a smoothed NDVI series.

    Start = first step of the run around the peak that stays above
    base + threshold * (peak - base). Pixels without a clear cycle get -1."""
    t, n = y.shape
    safe = np.where(np.isfinite(y), y, -np.inf)
    peak_step = np.argmax(safe, axis=0)
    peak = safe[peak_step, np.arange(n)]
    base = np.min(np.where(np.isfinite(y), y, np.inf), axis=0)
    ok = np.isfinite(peak) & np.isfinite(base) & (peak - base >= min_amplitude)
    with np.errstate(invalid="ignore"):
        above = safe >= np.where(ok, base + threshold * (peak - base), np.inf)
    steps = np.arange(t)[:, None]
    below_before = ~above & (steps < peak_step)
    below_after = ~above & (steps > peak_step)
    start = np.where(below_before.any(axis=0), t - np.argmax(below_before[::-1], axis=0), 0)
    end = np.where(below_after.any(axis=0), np.argmax(below_after, axis=0) - 1, t - 1)
    return {
        "start": np.where(ok, start, -1),
        "peak": np.where(ok, peak_step, -1),
        "length": np.where(ok, end - start + 1, -1),
        "peak_value": np.where(ok, peak, np.nan).astype(np.float32),
    }


def change_around(y: Arr, event_period: int, window: int) -> Arr:
    """Mean after minus mean before the event composite (NaN if either side has no data)."""

    def mean(block: Arr) -> Arr:
        count = np.isfinite(block).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.where(count > 0, np.nansum(block, axis=0) / count, np.nan))

    before = mean(y[max(0, event_period - window) : event_period])
    after = mean(y[event_period + 1 : event_period + 1 + window])
    return np.asarray(after - before, dtype=np.float32)


def log_ratio_db(after_db: Arr, before_db: Arr) -> Arr:
    """SAR change: in dB the log-ratio is a difference. Strongly negative = new smooth water."""
    return np.asarray(after_db - before_db, dtype=np.float32)


def damage_flag(flooded: Arr, ndvi_change: Arr, drop: float) -> Arr:
    """1 damaged (flooded AND NDVI fell by >= drop), 0 not, 255 unknown (no NDVI evidence)."""
    out = np.where(flooded & (ndvi_change <= -drop), 1, 0).astype(np.uint8)
    out[flooded & ~np.isfinite(ndvi_change)] = 255
    return out
