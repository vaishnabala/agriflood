from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import box

from agriflood.preprocess.align import event_geobox, write_cog_windows
from agriflood.preprocess.layers import (
    INDEX_NODATA,
    chip_windows,
    index_composite,
    permanent_water,
    slope_degrees,
    warped_reader,
)


def test_warped_reader_fills_gaps_and_keeps_classes(tmp_path: Path) -> None:
    gb = event_geobox(box(80.0, 17.0, 80.01, 17.01), "EPSG:32644", 10)
    src = tmp_path / "wc.tif"
    with rasterio.open(
        src, "w", driver="GTiff", width=40, height=40, count=1, dtype="uint8", nodata=0,
        crs="EPSG:4326", transform=from_origin(79.99, 17.02, 0.001, 0.001),
    ) as ds:  # fmt: skip
        ds.write(np.full((1, 40, 40), 40, np.uint8))
    read = warped_reader([src], gb, resampling=Resampling.nearest, fill=0, dtype="uint8")
    block = read(Window(0, 0, 32, 32))
    assert block.shape == (1, 32, 32) and set(np.unique(block)) == {40}


def test_permanent_water_threshold_and_nodata() -> None:
    occ = np.array([0, 79, 80, 100, 255], np.uint8)
    assert permanent_water(occ, 80).tolist() == [0, 0, 1, 1, 0]


def test_slope_of_known_plane() -> None:
    dem = np.tile(np.arange(10, dtype=np.float32) * 30.0, (10, 1))  # 45 degrees at 30 m
    assert np.allclose(slope_degrees(dem, 30.0), 45.0)


def test_index_composite_masks_cloud_and_takes_median() -> None:
    shape = (2, 4, 4)
    stack = {b: np.full(shape, 2000, np.uint16) for b in ("B03", "B04", "B08", "B11")}
    stack["B08"][:] = 4000
    stack["SCL"] = np.full(shape, 4, np.uint8)
    stack["SCL"][0] = 9  # first date fully cloudy
    stack["SCL"][1, 0, 0] = 9  # and one pixel cloudy on both
    out = index_composite(stack, offsets=[-1000, -1000], scl_classes=[9], dilate_px=0)
    assert out[0, 0, 0] == INDEX_NODATA
    assert out[0, 1, 1] == 5000  # NDVI = (0.3-0.1)/(0.3+0.1)


def test_chip_windows_filters_by_valid_fraction() -> None:
    valid = np.zeros((8, 8), bool)
    valid[:4, :4] = True
    valid[4:, 4:6] = True
    assert chip_windows(valid, 4, 0.5) == [
        {"row": 0, "col": 0, "valid_frac": 1.0},
        {"row": 4, "col": 4, "valid_frac": 0.5},
    ]


def test_write_cog_windows_skips_reads_outside_the_mask(tmp_path: Path) -> None:
    gb = event_geobox(box(80.0, 17.0, 80.05, 17.05), "EPSG:32644", 10)
    left, bottom, right, top = gb.affine.c, gb.affine.f - 2560, gb.affine.c + 2560, gb.affine.f
    calls: list[Window] = []

    def read(w: Window) -> np.ndarray:
        calls.append(w)
        return np.ones((1, int(w.height), int(w.width)), np.uint8)

    out = write_cog_windows(
        read, gb, tmp_path / "m.tif", bands=1, dtype="uint8", nodata=0, kind="categorical",
        mask_geom=box(left + 1, bottom + 1, right - 1, top - 1), window=256,
    )  # fmt: skip
    assert len(calls) == 1
    with rasterio.open(out) as ds:
        assert ds.read(1)[:256, :256].all() and not ds.read(1)[300:, 300:].any()


def test_warped_reader_with_nan_fill(tmp_path: Path) -> None:
    gb = event_geobox(box(80.0, 17.0, 80.01, 17.01), "EPSG:32644", 10)
    src = tmp_path / "dem.tif"
    with rasterio.open(
        src, "w", driver="GTiff", width=40, height=40, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(79.99, 17.02, 0.001, 0.001),
    ) as ds:  # fmt: skip
        ds.write(np.full((1, 40, 40), 12.5, np.float32))
    read = warped_reader([src], gb, resampling=Resampling.bilinear, fill=np.nan, dtype="float32")
    assert np.allclose(read(Window(0, 0, 32, 32)), 12.5)
