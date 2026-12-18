from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from agriflood.preprocess.align import to_crs
from agriflood.preprocess.s1 import int16_to_db, load_s1_group, s1_block_to_int16, s1_int16_lazy

CRS = "EPSG:32646"


def _rtc_item(
    tmp: Path, name: str, x0: float, y1: float, value: float, size: int = 100
) -> pystac.Item:
    """Synthetic RTC-like item: float32 linear VV/VH, nodata -32768, 10 m UTM."""
    tf = from_origin(x0, y1, 10, 10)
    # real STAC items always carry a WGS84 footprint, and odc-stac refuses items without one
    foot = to_crs(box(x0, y1 - size * 10, x0 + size * 10, y1), CRS, "EPSG:4326")
    item = pystac.Item(
        name,
        geometry=mapping(foot),
        bbox=list(foot.bounds),
        datetime=datetime(2022, 6, 16, 11, 57, tzinfo=UTC),
        properties={},
    )
    item.properties.update(
        {"proj:code": CRS, "proj:shape": [size, size], "proj:transform": list(tf)[:6]}
    )
    for band, scale in (("vv", 1.0), ("vh", 0.1)):
        arr = np.full((size, size), value * scale, np.float32)
        p = tmp / f"{name}_{band}.tif"
        with rasterio.open(
            p, "w", driver="GTiff", height=size, width=size, count=1, dtype="float32",
            crs=CRS, transform=tf, nodata=-32768,
        ) as ds:  # fmt: skip
            ds.write(arr, 1)
        asset = pystac.Asset(str(p), media_type="image/tiff; application=geotiff")
        asset.extra_fields["raster:bands"] = [{"nodata": -32768, "data_type": "float32"}]
        item.add_asset(band, asset)
    return item


def test_block_conversion_handles_all_invalid_kinds() -> None:
    lin = np.array([0.1, -32768.0, np.nan, 0.0, -1.0, 1e-9], dtype=np.float32)
    q = s1_block_to_int16(lin)
    db = int16_to_db(q)
    assert db[0] == pytest.approx(-10.0, abs=0.006)
    assert np.isnan(db[1]) and np.isnan(db[2]) and np.isnan(db[3]) and np.isnan(db[4])
    assert db[5] == pytest.approx(-60.0, abs=0.006)  # tiny but positive: clamped, still valid


def test_load_group_mosaics_two_frames_and_marks_outside_nodata(tmp_path: Path) -> None:
    # two frames side by side (x 0-1000 and 1000-2000 m), a grid that sticks out 300 m to the east
    a = _rtc_item(tmp_path, "a", 500000, 3000000, 0.1)
    b = _rtc_item(tmp_path, "b", 501000, 3000000, 0.1)
    gb = GeoBox.from_bbox((500000, 2999000, 502300, 3000000), crs=CRS, resolution=10)
    lin = load_s1_group([a, b], gb, chunk=64)
    assert lin.shape == (2, gb.height, gb.width)
    q = s1_int16_lazy(lin).compute()
    db = int16_to_db(q)
    assert db[0, :, :200].mean() == pytest.approx(-10.0, abs=0.01)  # seamless across the frame join
    assert db[1, :, :200].mean() == pytest.approx(-20.0, abs=0.01)  # VH was 10x lower
    assert np.isnan(db[:, :, 205:]).all()  # beyond the footprint -> nodata, never a fake -90 dB
    assert (q[:, :, 205:] == -32768).all()


def test_two_solar_days_in_one_group_is_an_error(tmp_path: Path) -> None:
    a = _rtc_item(tmp_path, "a", 500000, 3000000, 0.1)
    b = _rtc_item(tmp_path, "b", 501000, 3000000, 0.1)
    b.datetime = datetime(2022, 6, 17, 11, 57, tzinfo=UTC)
    gb = GeoBox.from_bbox((500000, 2999000, 502000, 3000000), crs=CRS, resolution=10)
    with pytest.raises(ValueError, match="one solar day"):
        load_s1_group([a, b], gb)
