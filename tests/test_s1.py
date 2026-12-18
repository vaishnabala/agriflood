import dask.array as da
import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from agriflood.preprocess.s1 import (
    db_to_int16,
    db_to_linear,
    group_scenes,
    int16_to_db,
    lee_filter,
    lee_filter_dask,
    linear_to_db,
    vv_vh_ratio_db,
)

ENL = 4.4


def _speckled(value: float, shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Multiplicative gamma speckle (mean = value, coefficient of variation = 1/sqrt(ENL))."""
    rng = np.random.default_rng(seed)
    return (value * rng.gamma(ENL, 1.0 / ENL, size=shape)).astype(np.float32)


def test_db_roundtrip_and_known_values() -> None:
    lin = np.array([1.0, 0.1, 0.01, 0.001], dtype=np.float32)
    db = linear_to_db(lin)
    assert db == pytest.approx([0, -10, -20, -30], abs=1e-4)
    assert db_to_linear(db) == pytest.approx(lin, rel=1e-4)


def test_zero_is_clamped_not_minus_inf_and_nan_propagates() -> None:
    db = linear_to_db(np.array([0.0, np.nan, 1e-9], dtype=np.float32), min_linear=1e-6)
    assert db[0] == pytest.approx(-60.0) and db[2] == pytest.approx(-60.0)
    assert np.isnan(db[1])


def test_ratio_is_difference_of_db_equals_db_of_ratio() -> None:
    vv, vh = np.float32(0.1), np.float32(0.01)
    r = vv_vh_ratio_db(linear_to_db(np.array([vv])), linear_to_db(np.array([vh])))
    assert r[0] == pytest.approx(10 * np.log10(vv / vh), abs=1e-4)


def test_int16_quantisation_error_and_nodata() -> None:
    rng = np.random.default_rng(1)
    db = rng.uniform(-35, 5, 10_000).astype(np.float32)
    db[::7] = np.nan
    q = db_to_int16(db)
    assert q.dtype == np.int16 and (q[::7] == -32768).all()
    back = int16_to_db(q)
    assert np.isnan(back[::7]).all()
    ok = ~np.isnan(db)
    assert np.abs(back[ok] - db[ok]).max() <= 0.005 + 1e-6  # half a 0.01 dB step


def test_lee_reduces_speckle_in_homogeneous_area() -> None:
    x = _speckled(0.05, (200, 200))
    y = lee_filter(x, size=7, enl=ENL)
    assert y.std() < 0.5 * x.std()
    assert y.mean() == pytest.approx(x.mean(), rel=0.02)  # radiometry preserved


def test_lee_preserves_step_edge_better_than_mean_filter() -> None:
    x = np.concatenate([_speckled(0.2, (100, 60)), _speckled(0.01, (100, 60), seed=1)], axis=1)
    y = lee_filter(x, size=7, enl=ENL)

    # Contrast between the two halves, measured 4 px either side of the edge (true value is 20).
    def contrast(a: np.ndarray) -> float:
        return float(a[:, 56:60].mean() / a[:, 60:64].mean())

    mean_filtered = uniform_filter(x, 7)
    assert contrast(y) > 2 * contrast(mean_filtered)  # measured: Lee ~8.3 vs mean ~3.1
    assert contrast(y) > 5


def test_lee_ignores_nan_and_keeps_them_nan() -> None:
    x = _speckled(0.05, (60, 60))
    x[10:14, 10:14] = np.nan
    y = lee_filter(x, size=5, enl=ENL)
    assert np.isnan(y[10:14, 10:14]).all()
    assert not np.isnan(y[~np.isnan(x)]).any()  # no NaN leakage into valid pixels


def test_chunked_lee_is_identical_to_unchunked() -> None:
    x = _speckled(0.05, (130, 170))
    x[40:44, 50:52] = np.nan
    full = lee_filter(x, size=5, enl=ENL)
    chunked = lee_filter_dask(da.from_array(x, chunks=(37, 41)), size=5, enl=ENL).compute()
    np.testing.assert_allclose(chunked, full, rtol=1e-6, atol=1e-7, equal_nan=True)


def test_group_scenes_by_date_orbit_state() -> None:
    recs = [
        {
            "id": "b",
            "datetime": "2022-07-14T00:30:00+00:00",
            "sat:relative_orbit": 19,
            "sat:orbit_state": "descending",
        },
        {
            "id": "a",
            "datetime": "2022-07-14T00:30:25+00:00",
            "sat:relative_orbit": 19,
            "sat:orbit_state": "descending",
        },
        {
            "id": "c",
            "datetime": "2022-07-14T12:00:00+00:00",
            "sat:relative_orbit": 129,
            "sat:orbit_state": "ascending",
        },
    ]
    g = group_scenes(recs)
    assert g[("2022-07-14", 19, "descending")] == ["a", "b"]
    assert g[("2022-07-14", 129, "ascending")] == ["c"]
    assert len(g) == 2


def test_footprint_coverage_union_and_partial() -> None:
    from shapely.geometry import box

    from agriflood.preprocess.s1 import footprint_coverage

    region = box(0, 0, 10, 10)
    assert footprint_coverage([box(0, 0, 5, 10)], region) == pytest.approx(0.5)
    # two overlapping frames are a union, not a sum
    assert footprint_coverage([box(0, 0, 6, 10), box(4, 0, 10, 10)], region) == pytest.approx(1.0)
    assert (
        footprint_coverage([box(20, 20, 30, 30)], region) == 0.0
    )  # touches the bbox, not the region
    assert footprint_coverage([], region) == 0.0


def test_pair_pre_flood_requires_same_orbit_and_state() -> None:
    from agriflood.preprocess.s1 import pair_pre_flood

    pre = [("2022-07-02", 92, "descending"), ("2022-07-07", 165, "descending")]
    flood = [
        ("2022-07-14", 92, "descending"),
        ("2022-07-16", 129, "ascending"),  # no matching pre-flood scene -> not a pair
        ("2022-07-19", 165, "descending"),
    ]
    pairs = pair_pre_flood(pre, flood)
    assert pairs == [
        (("2022-07-02", 92, "descending"), ("2022-07-14", 92, "descending")),
        (("2022-07-07", 165, "descending"), ("2022-07-19", 165, "descending")),
    ]
    # same orbit number but different state (ascending vs descending) is NOT the same geometry
    assert pair_pre_flood([("d", 41, "ascending")], [("e", 41, "descending")]) == []
