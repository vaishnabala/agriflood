from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from agriflood.data.cog import assert_cog, cog_summary, validate_cog, write_cog

TRANSFORM = from_origin(80.0, 18.0, 0.001, 0.001)


def _plain_tiff(path: Path, arr: np.ndarray) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
        dtype=arr.dtype, crs="EPSG:4326", transform=TRANSFORM,
    ) as ds:  # fmt: skip
        ds.write(arr)


def test_write_cog_is_valid_with_overviews(tmp_path: Path) -> None:
    arr = np.random.default_rng(0).integers(0, 100, (1, 1200, 1500), dtype=np.uint8)
    out = write_cog(arr, TRANSFORM, "EPSG:4326", tmp_path / "a.tif", kind="categorical", nodata=0)
    ok, errors, _ = validate_cog(out)
    assert ok, errors
    s = cog_summary(out)
    assert s["blocks"] == [512, 512] and s["overviews"] and s["nodata"] == 0
    with rasterio.open(out) as ds:
        assert np.array_equal(ds.read(), arr)  # lossless


def test_plain_striped_tiff_is_not_a_cog(tmp_path: Path) -> None:
    p = tmp_path / "plain.tif"
    _plain_tiff(p, np.zeros((1, 1200, 1500), dtype=np.uint8))
    assert not validate_cog(p)[0]
    with pytest.raises(ValueError, match="not a valid COG"):
        assert_cog(p)


def test_categorical_overview_never_invents_classes(tmp_path: Path) -> None:
    arr = np.zeros((1, 1024, 1024), dtype=np.uint8)
    arr[:, :, 512:] = 80
    out = write_cog(arr, TRANSFORM, "EPSG:4326", tmp_path / "c.tif", kind="categorical")
    with rasterio.open(out) as ds:
        ov = ds.read(1, out_shape=(ds.height // ds.overviews(1)[0], ds.width // ds.overviews(1)[0]))
    assert set(np.unique(ov).tolist()) <= {0, 80}


def test_rejects_2d_array(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bands, rows, cols"):
        write_cog(
            np.zeros((4, 4), dtype=np.uint8),
            TRANSFORM,
            "EPSG:4326",
            tmp_path / "x.tif",
            kind="continuous",
        )
