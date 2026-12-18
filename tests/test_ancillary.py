from pathlib import Path

import numpy as np
import pystac
import pytest
import rasterio
from rasterio.transform import from_origin

from agriflood.data.ancillary import mosaic_to_cog, signed_hrefs
from agriflood.data.cog import assert_cog


def _tile(path: Path, west: float, north: float, value: int) -> str:
    arr = np.full((1, 100, 100), value, dtype=np.uint8)
    with rasterio.open(
        path, "w", driver="GTiff", height=100, width=100, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(west, north, 0.01, 0.01), nodata=0,
    ) as ds:  # fmt: skip
        ds.write(arr)
    return str(path)


def test_mosaic_two_tiles_and_clip_to_valid_cog(tmp_path: Path) -> None:
    left = _tile(tmp_path / "l.tif", 80.0, 18.0, 40)  # covers lon 80-81
    right = _tile(tmp_path / "r.tif", 81.0, 18.0, 80)  # covers lon 81-82
    out = mosaic_to_cog(
        [left, right], (80.5, 17.2, 81.5, 17.8), tmp_path / "o.tif", kind="categorical", nodata=0
    )
    assert_cog(out)
    with rasterio.open(out) as ds:
        arr = ds.read()
        assert (ds.height, ds.width) == (60, 100)
        assert ds.transform.c == pytest.approx(80.5) and ds.transform.f == pytest.approx(17.8)
        assert ds.nodata == 0
    assert set(np.unique(arr).tolist()) == {40, 80}
    assert arr[0, 0, 0] == 40 and arr[0, 0, -1] == 80  # seam at lon 81


def test_mosaic_leaves_no_temp_dirs(tmp_path: Path) -> None:
    import glob
    import tempfile

    before = set(glob.glob(f"{tempfile.gettempdir()}/agriflood_mosaic_*"))
    a = _tile(tmp_path / "a.tif", 80.0, 18.0, 1)
    mosaic_to_cog([a], (80.1, 17.1, 80.5, 17.5), tmp_path / "o.tif", kind="categorical")
    assert set(glob.glob(f"{tempfile.gettempdir()}/agriflood_mosaic_*")) == before


def test_mosaic_rejects_empty_and_mixed_crs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no tiles"):
        mosaic_to_cog([], (0, 0, 1, 1), tmp_path / "x.tif", kind="categorical")
    a = _tile(tmp_path / "a.tif", 80.0, 18.0, 1)
    other = tmp_path / "b.tif"
    with rasterio.open(
        other, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8",
        crs="EPSG:32644", transform=from_origin(500000, 2000000, 10, 10),
    ) as ds:  # fmt: skip
        ds.write(np.ones((1, 10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="different CRS"):
        mosaic_to_cog([a, str(other)], (80, 17, 81, 18), tmp_path / "x.tif", kind="categorical")


def test_signed_hrefs_applies_signer() -> None:
    from datetime import UTC, datetime

    it = pystac.Item("i", None, None, datetime(2021, 1, 1, tzinfo=UTC), {})
    it.add_asset("map", pystac.Asset("https://x/y.tif"))
    assert signed_hrefs([it], "map", lambda h: h + "?sig") == ["https://x/y.tif?sig"]
