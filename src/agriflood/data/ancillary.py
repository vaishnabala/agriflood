"""ESA WorldCover (cropland) and JRC Global Surface Water (permanent water), clipped to an AOI.

Both come from the Planetary Computer STAC. Clipping stays on the native lon/lat grid;
reprojection to the common UTM 10 m grid is Phase 2.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pystac
import rasterio
import rasterio.io
import rasterio.windows
from pystac_client import Client
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry.base import BaseGeometry

from agriflood.core.config import BBox
from agriflood.data.cog import Kind, translate_to_cog
from agriflood.data.stac import STAC_API

WORLDCOVER = "esa-worldcover"
JRC_GSW = "jrc-gsw"
WORLDCOVER_CROPLAND = 40  # ESA WorldCover class value for cropland


def find_items(
    collection: str, bbox: BBox, *, datetime: str | None = None, client: Client | None = None
) -> list[pystac.Item]:
    cl = client or Client.open(STAC_API)
    kw: dict[str, object] = {"collections": [collection], "bbox": list(bbox)}
    if datetime:
        kw["datetime"] = datetime
    return sorted(cl.search(**kw).items(), key=lambda i: i.id)  # type: ignore[arg-type]


def mosaic_to_cog(
    hrefs: Sequence[str],
    bbox: BBox,
    out_path: Path,
    *,
    kind: Kind,
    nodata: float,
    mask_geom: BaseGeometry | None = None,
    window: int = 2048,
) -> Path:
    """Mosaic tiles on their shared pixel grid, cut to ``bbox``, optionally mask to a polygon.

    Reads at most ``window`` x ``window`` pixels at a time from each tile, so peak memory is a
    few MB whatever the AOI size. Pixels outside ``mask_geom`` (EPSG:4326) are set to ``nodata``.
    The result is written to a temporary tiled GeoTIFF, then converted to a COG block by block.
    """
    if not hrefs:
        raise ValueError("no tiles to mosaic")
    with ExitStack() as stack:
        dss = [stack.enter_context(rasterio.open(h)) for h in hrefs]
        ref = dss[0]
        if any(d.crs != ref.crs for d in dss):
            raise ValueError("tiles have different CRS")
        if mask_geom is not None and ref.crs.to_epsg() != 4326:
            raise ValueError("mask_geom is EPSG:4326 but the tiles are not")
        res_x, res_y = ref.transform.a, -ref.transform.e
        for d in dss:
            ox = (d.transform.c - ref.transform.c) / res_x
            oy = (ref.transform.f - d.transform.f) / res_y
            same_res = np.isclose(d.transform.a, res_x) and np.isclose(-d.transform.e, res_y)
            if not same_res or abs(ox - round(ox)) > 1e-3 or abs(oy - round(oy)) > 1e-3:
                raise ValueError("tiles are not on a common pixel grid")
        west, south, east, north = bbox
        col0 = int(np.floor(_snap((west - ref.transform.c) / res_x)))
        col1 = int(np.ceil(_snap((east - ref.transform.c) / res_x)))
        row0 = int(np.floor(_snap((ref.transform.f - north) / res_y)))
        row1 = int(np.ceil(_snap((ref.transform.f - south) / res_y)))
        width, height = col1 - col0, row1 - row0
        out_tf = Affine(
            res_x, 0, ref.transform.c + col0 * res_x, 0, -res_y, ref.transform.f - row0 * res_y
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix="agriflood_mosaic_"))
        try:
            tmp = tmp_dir / "mosaic.tif"
            with rasterio.open(
                tmp, "w", driver="GTiff", width=width, height=height, count=ref.count,
                dtype=ref.dtypes[0], crs=ref.crs, transform=out_tf, nodata=nodata,
                tiled=True, blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER",
            ) as dst:  # fmt: skip
                for r in range(0, height, window):
                    for c in range(0, width, window):
                        w = Window(c, r, min(window, width - c), min(window, height - r))
                        buf = np.full(
                            (ref.count, int(w.height), int(w.width)), nodata, ref.dtypes[0]
                        )
                        _paste_tiles(dss, ref, out_tf, w, buf, nodata)
                        if mask_geom is not None:
                            inside = geometry_mask(
                                [mask_geom], out_shape=buf.shape[1:],
                                transform=rasterio.windows.transform(w, out_tf), invert=True,
                            )  # fmt: skip
                            buf[:, ~inside] = nodata
                        dst.write(buf, window=w)
            return translate_to_cog(tmp, out_path, kind=kind, nodata=nodata)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _snap(x: float, tol: float = 1e-6) -> float:
    """Snap values within ``tol`` of an integer to it, so floor/ceil ignore float noise."""
    r = round(x)
    return float(r) if abs(x - r) < tol else x


def _paste_tiles(
    dss: Sequence[rasterio.io.DatasetReader],
    ref: rasterio.io.DatasetReader,
    out_tf: Affine,
    w: Window,
    buf: npt.NDArray[np.generic],
    nodata: float,
) -> None:
    """Fill ``buf`` (the output window ``w``) from every tile that overlaps it."""
    res_x, res_y = out_tf.a, -out_tf.e
    for d in dss:
        # output-window pixel box expressed in this tile's pixel coordinates
        c_off = round((out_tf.c - d.transform.c) / res_x) + int(w.col_off)
        r_off = round((d.transform.f - out_tf.f) / res_y) + int(w.row_off)
        src = Window(c_off, r_off, int(w.width), int(w.height))
        inter = src.intersection(Window(0, 0, d.width, d.height)) if _overlaps(src, d) else None
        if inter is None:
            continue
        data = d.read(window=inter)
        dc, dr = int(inter.col_off) - c_off, int(inter.row_off) - r_off
        sub = buf[:, dr : dr + data.shape[1], dc : dc + data.shape[2]]
        valid = data != nodata if d.nodata is None else data != d.nodata
        sub[valid] = data[valid]


def _overlaps(win: Window, d: rasterio.io.DatasetReader) -> bool:
    return bool(
        win.col_off < d.width
        and win.col_off + win.width > 0
        and win.row_off < d.height
        and win.row_off + win.height > 0
    )


def signed_hrefs(items: Sequence[pystac.Item], asset: str, sign: Callable[[str], str]) -> list[str]:
    return [sign(i.assets[asset].href) for i in items]
