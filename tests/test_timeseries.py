import datetime as dt

import numpy as np

from agriflood.timeseries.series import (
    change_around,
    composite,
    damage_flag,
    fill_gaps,
    period_index,
    phenology,
    smooth,
)

NAN = np.nan


def _col(*v: float) -> np.ndarray:
    return np.array(v, np.float32)[:, None]


def test_periods_and_max_composite() -> None:
    start = dt.date(2022, 6, 1)
    days = [start, start + dt.timedelta(9), start + dt.timedelta(10), dt.date(2022, 5, 31)]
    idx = period_index(days, start, dt.date(2022, 6, 30), 10)
    assert idx == [0, 0, 1, -1]
    out = composite(_col(0.2, 0.5, NAN, 0.9), idx, 3)
    assert out[0, 0] == 0.5 and np.isnan(out[1:, 0]).all()


def test_gap_filling_is_bounded_and_never_extrapolates() -> None:
    y = _col(NAN, 0.0, NAN, 0.4, NAN, NAN, NAN, 0.8, NAN)
    out = fill_gaps(y, max_gap=2)[:, 0]
    assert np.isclose(out[2], 0.2)
    assert np.isnan(out[[0, 4, 5, 6, 8]]).all()


def test_smoothing_keeps_gaps_and_reduces_noise() -> None:
    t = np.arange(15)
    clean = np.sin(t / 5).astype(np.float32)
    noisy = clean + np.where(t % 2 == 0, 0.1, -0.1)
    noisy[7] = NAN
    out = smooth(noisy[:, None].astype(np.float32), 5, 2)[:, 0]
    assert np.isnan(out[7])
    keep = np.isfinite(out)
    assert np.abs(out - clean)[keep].mean() < np.abs(noisy - clean)[keep].mean()


def test_phenology_of_a_known_season() -> None:
    y = _col(0.1, 0.1, 0.2, 0.5, 0.7, 0.8, 0.7, 0.5, 0.2, 0.1)
    p = phenology(np.hstack([y, np.full_like(y, 0.3)]))
    assert (p["start"][0], p["peak"][0], p["length"][0]) == (3, 5, 5)
    assert p["start"][1] == -1  # flat curve: no season


def test_change_and_damage_flags() -> None:
    y = _col(0.6, 0.6, 0.1, 0.2, 0.2)
    change = change_around(y, event_period=2, window=2)
    assert np.isclose(change[0], -0.4)
    flags = damage_flag(
        np.array([True, True, False, True]), np.array([-0.4, -0.05, -0.4, NAN]), 0.15
    )
    assert flags.tolist() == [1, 0, 0, 255]
