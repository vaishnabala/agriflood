from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from agriflood.analytics.zonal import indicator_bands, zonal_impact
from agriflood.inference.flood import classify, water_score
from agriflood.inference.tiled import predict_tiled, tile_origins
from agriflood.inference.vectorise import flood_polygons


def test_tiles_cover_the_whole_length() -> None:
    assert tile_origins(100, 40, 30) == [0, 30, 60]
    assert tile_origins(20, 40, 30) == [0]


def test_identity_predictor_is_reproduced_exactly() -> None:
    x = np.random.default_rng(0).random((1, 90, 110)).astype(np.float32)
    out = predict_tiled(x, lambda b: b[:, 0], tile=32, overlap=8)
    assert np.allclose(out, x[0], atol=1e-6)


def test_blending_reduces_seams() -> None:
    def edge_biased(b: np.ndarray) -> np.ndarray:  # a model that is wrong near its tile border
        out = np.zeros((len(b), 32, 32), np.float32)
        out[:, :, :4] = out[:, :, -4:] = 1.0
        return out

    x = np.zeros((1, 32, 120), np.float32)
    hard = predict_tiled(x, edge_biased, tile=32, overlap=0)
    soft = predict_tiled(x, edge_biased, tile=32, overlap=16)
    jump = lambda a: np.abs(np.diff(a[0, 8:-8])).max()  # noqa: E731
    assert jump(soft) < jump(hard)


def test_classify_priorities() -> None:
    f = [np.array([True, True, True, True, False])]
    seen = [np.array([True, True, True, False, True])]
    pre = [np.array([False, True, False, False, False])]
    perm = np.array([False, False, False, False, False])
    steep = np.array([False, False, True, False, False])
    assert classify(f, seen, pre, perm, steep).tolist() == [1, 2, 0, 255, 0]


def test_water_score_is_half_at_threshold() -> None:
    assert water_score(np.array([-15.0]), -15.0)[0] == 0.5


def _write(path: Path, bands: np.ndarray) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", width=bands.shape[2], height=bands.shape[1],
        count=bands.shape[0], dtype="uint8", photometric="MINISBLACK", crs="EPSG:32644",
        transform=from_origin(500000, 1900100, 10, 10),
    ) as ds:  # fmt: skip
        ds.write(bands)


def test_zonal_hectares_match_hand_count(tmp_path: Path) -> None:
    classes = np.zeros((10, 10), np.uint8)
    classes[:5, :] = 1  # 50 flooded pixels
    classes[9, :] = 255  # 10 unobserved
    wc = np.full((10, 10), 40, np.uint8)
    wc[:, 5:] = 10  # half cropland
    _write(tmp_path / "ind.tif", indicator_bands(classes, wc))
    regions = gpd.GeoDataFrame(
        {"shape_id": ["a"], "name": ["A"]},
        geometry=[box(500000, 1900000, 500100, 1900100)], crs="EPSG:32644",
    )  # fmt: skip
    r = zonal_impact(tmp_path / "ind.tif", regions)[0]
    assert (r["region_ha"], r["observed_ha"], r["flooded_ha"]) == (1.0, 0.9, 0.5)
    assert (r["cropland_observed_ha"], r["flooded_cropland_ha"]) == (0.45, 0.25)
    assert r["pct_cropland_flooded"] == 55.56


def test_zonal_rejects_alpha_band(tmp_path: Path) -> None:
    with rasterio.open(
        tmp_path / "rgba.tif",
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=4,
        dtype="uint8",
        crs="EPSG:32644",
        transform=from_origin(500000, 1900040, 10, 10),
    ) as ds:  # fmt: skip  (GDAL's default for 4 x uint8 is RGBA)
        ds.write(np.ones((4, 4, 4), np.uint8))
    regions = gpd.GeoDataFrame(
        {"shape_id": ["a"], "name": ["A"]},
        geometry=[box(500000, 1900000, 500040, 1900040)], crs="EPSG:32644",
    )  # fmt: skip
    with pytest.raises(ValueError, match="alpha"):
        zonal_impact(tmp_path / "rgba.tif", regions)


def test_polygons_drop_small_patches(tmp_path: Path) -> None:
    a = np.zeros((1, 40, 40), np.uint8)
    a[0, :10, :10] = 1  # 1 ha
    a[0, 30, 30] = 1  # 100 m2
    _write(tmp_path / "c.tif", a)
    polys = list(flood_polygons(tmp_path / "c.tif", min_area_m2=5000))
    assert len(polys) == 1 and polys[0][1] == 10_000
