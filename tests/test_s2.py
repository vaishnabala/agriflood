from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agriflood.preprocess.s2 import (
    apply_mask,
    baseline_offset,
    cloud_mask,
    false_colour_png,
    mndwi,
    ndvi,
    ndwi,
    reflectance,
    s1_composite_png,
    scl_to_10m,
)


def test_baseline_offset_applies_from_04_00() -> None:
    assert baseline_offset("04.00") == -1000
    assert baseline_offset("05.10") == -1000
    assert baseline_offset("03.01") == 0
    assert baseline_offset("02.14") == 0


def test_reflectance_offset_scale_nodata_and_clamp() -> None:
    dn = np.array([0, 500, 1000, 1500, 11000], dtype=np.uint16)
    r = reflectance(dn, offset=-1000, scale=1e-4, nodata=0)
    assert np.isnan(r[0])  # nodata stays nodata, not "-0.1"
    assert r[1] == 0.0  # below the offset clamps to 0
    assert r[2] == 0.0 and r[3] == pytest.approx(0.05) and r[4] == pytest.approx(1.0)


def test_forgetting_offset_biases_ndvi() -> None:
    # same ground truth: red DN 1600, nir DN 3600 (baseline >= 04.00)
    red_dn, nir_dn = np.array([1600], np.uint16), np.array([3600], np.uint16)
    right = ndvi(reflectance(nir_dn), reflectance(red_dn))[0]
    wrong = ndvi(reflectance(nir_dn, offset=0), reflectance(red_dn, offset=0))[0]
    assert right == pytest.approx((0.26 - 0.06) / (0.26 + 0.06))  # 0.625
    assert wrong < right - 0.1  # the bias is large, not a rounding detail


def test_indices_known_values_and_zero_denominator() -> None:
    a, b = np.array([0.4, 0.0, np.nan], np.float32), np.array([0.2, 0.0, 0.2], np.float32)
    out = ndvi(a, b)
    assert out[0] == pytest.approx(1 / 3) and np.isnan(out[1]) and np.isnan(out[2])
    g, n, s = np.float32(0.3), np.float32(0.1), np.float32(0.05)
    assert ndwi(np.array([g]), np.array([n]))[0] > 0  # water-like
    assert mndwi(np.array([g]), np.array([s]))[0] == pytest.approx((g - s) / (g + s))


def test_scl_upsample_is_nearest_and_doubles_shape() -> None:
    scl = np.array([[6, 9], [4, 3]], dtype=np.uint8)
    up = scl_to_10m(scl)
    assert up.shape == (4, 4) and set(np.unique(up)) == {3, 4, 6, 9}
    assert (up[:2, :2] == 6).all() and (up[2:, 2:] == 3).all()


def test_cloud_mask_classes_water_kept_and_dilation() -> None:
    scl = np.full((21, 21), 4, np.uint8)  # vegetation
    scl[10, 10] = 9  # one high-probability cloud pixel
    scl[2, 2] = 6  # isolated water, far from cloud
    scl[10, 11] = 6  # water directly next to cloud
    m0 = cloud_mask(scl, [0, 1, 3, 8, 9, 10], dilate_px=0)
    assert m0[10, 10] and m0.sum() == 1
    assert not m0[2, 2] and not m0[10, 11]  # water is never a mask seed
    m2 = cloud_mask(scl, [0, 1, 3, 8, 9, 10], dilate_px=2)
    assert m2[8:13, 8:13].all() and m2.sum() == 25  # grown by 2 px (square structure)
    assert not m2[2, 2]  # far water stays
    assert m2[10, 11]  # adjacent water IS lost to dilation (documented trade-off)


def test_cloud_mask_ignores_water_class_even_if_listed() -> None:
    scl = np.full((5, 5), 6, np.uint8)
    assert not cloud_mask(scl, [6, 9]).any()


def test_apply_mask_sets_nan_without_mutating_input() -> None:
    x = np.ones((3, 3), np.float32)
    m = np.zeros((3, 3), bool)
    m[1, 1] = True
    y = apply_mask(x, m)
    assert np.isnan(y[1, 1]) and x[1, 1] == 1.0


def test_false_colour_and_sar_previews(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    nir, red, green = (rng.uniform(0.02, 0.5, (300, 400)).astype(np.float32) for _ in range(3))
    nir[:10] = np.nan  # clouds must not crash the stretch
    p = false_colour_png(nir, red, green, tmp_path / "fc.png", max_size=100)
    img = Image.open(p)
    assert img.mode == "RGB" and max(img.size) <= 134 and np.asarray(img).std() > 10
    vv = rng.uniform(-25, 0, (50, 60)).astype(np.float32)
    q = s1_composite_png(vv, vv - 6, tmp_path / "s1.png")
    assert Image.open(q).size == (60, 50)
