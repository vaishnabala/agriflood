"""Common analysis grid and windowed, polygon-masked COG writing.

Every layer of an event (S1, S2 indices, WorldCover, JRC, slope) is resampled onto ONE grid:
the event's UTM zone, 10 m pixels, origin on a 10 m lattice, bounds = the district polygons.
Memory is bounded by construction: a lazy dask array is computed one ``window`` x ``window`` piece
at a time and written to a temporary tiled GeoTIFF, which is then converted to a COG block by block.

CRS choice: UTM is metric and equal-area enough at this scale (one zone per AOI), so pixel area is
constant (100 m2) and hectares are a pixel count; a lon/lat grid is not (see the Phase 1 area bug).
Resampling: bilinear for continuous fields (backscatter, reflectance), nearest for masks/classes.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import numpy.typing as npt
import rasterio
import shapely
from odc.geo.geobox import GeoBox
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from agriflood.data.cog import Kind, translate_to_cog


def to_crs(geom: BaseGeometry, src: str, dst: str) -> BaseGeometry:
    """Reproject a shapely geometry (always lon/lat <-> projected, x/y order)."""
    tr = Transformer.from_crs(src, dst, always_xy=True)

    def fn(coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        x, y = tr.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])

    out: BaseGeometry = shapely.transform(geom, fn)
    return out


def event_geobox(geom_wgs84: BaseGeometry, crs: str, resolution: float = 10.0) -> GeoBox:
    """Grid covering ``geom_wgs84`` in ``crs``, origin snapped to multiples of ``resolution``."""
    minx, miny, maxx, maxy = to_crs(geom_wgs84, "EPSG:4326", crs).bounds
    r = resolution
    snapped = (
        np.floor(minx / r) * r,
        np.floor(miny / r) * r,
        np.ceil(maxx / r) * r,
        np.ceil(maxy / r) * r,
    )
    return GeoBox.from_bbox(snapped, crs=crs, resolution=r)


def windows(height: int, width: int, size: int) -> Iterator[Window]:
    for r in range(0, height, size):
        for c in range(0, width, size):
            yield Window(c, r, min(size, width - c), min(size, height - r))


def write_cog_windows(
    read: Callable[[Window], npt.NDArray[Any]],
    geobox: GeoBox,
    out_path: Path,
    *,
    bands: int,
    dtype: str,
    nodata: float,
    kind: Kind,
    mask_geom: BaseGeometry | None = None,
    valid_geom: BaseGeometry | None = None,
    window: int = 2048,
    descriptions: tuple[str, ...] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> Path:
    """Fill a COG on ``geobox`` window by window from ``read(window) -> (bands, h, w)``.

    Peak memory is about one window. Pixels outside ``mask_geom`` (grid CRS) become ``nodata``.
    Windows that do not touch ``valid_geom`` (where data can exist at all, e.g. a scene
    footprint) are written as nodata WITHOUT calling ``read``.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="agriflood_align_"))
    try:
        tmp = tmp_dir / "aligned.tif"
        with rasterio.open(
            tmp, "w", driver="GTiff", width=geobox.width, height=geobox.height, count=bands,
            dtype=dtype, crs=str(geobox.crs), transform=geobox.affine, nodata=nodata,
            tiled=True, blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER",
            # data bands, never RGB(A): a 4-band uint8 file would otherwise mask on band 4
            photometric="MINISBLACK",
        ) as dst:  # fmt: skip
            if descriptions:
                for i, d in enumerate(descriptions, start=1):
                    dst.set_band_description(i, d)
            all_windows = list(windows(geobox.height, geobox.width, window))
            computed = 0
            for n, w in enumerate(all_windows, start=1):
                if progress is not None:
                    progress(n, len(all_windows), computed)
                box_w = box(*window_bounds(w, geobox.affine))
                skip = any(
                    g is not None and not g.intersects(box_w) for g in (valid_geom, mask_geom)
                )
                if skip:
                    dst.write(
                        np.full((bands, int(w.height), int(w.width)), nodata, dtype), window=w
                    )
                    continue
                computed += 1
                block = read(w)
                if mask_geom is not None:
                    inside = geometry_mask(
                        [mask_geom], out_shape=block.shape[1:],
                        transform=window_transform(w, geobox.affine), invert=True,
                    )  # fmt: skip
                    block[:, ~inside] = nodata
                dst.write(block, window=w)
        return translate_to_cog(tmp, out_path, kind=kind, nodata=nodata)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def slices(w: Window) -> tuple[slice, slice]:
    return (
        slice(int(w.row_off), int(w.row_off + w.height)),
        slice(int(w.col_off), int(w.col_off + w.width)),
    )


def write_masked_cog(
    lazy: da.Array,
    geobox: GeoBox,
    out_path: Path,
    *,
    nodata: float,
    kind: Kind,
    mask_geom: BaseGeometry | None = None,
    valid_geom: BaseGeometry | None = None,
    window: int = 2048,
    workers: int = 4,
    descriptions: tuple[str, ...] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> Path:
    """``write_cog_windows`` for a lazy dask array (bands, y, x) already on ``geobox``."""
    if lazy.ndim != 3 or tuple(lazy.shape[1:]) != (geobox.height, geobox.width):
        raise ValueError(f"array {lazy.shape} does not match geobox {geobox.shape}")

    def read(w: Window) -> npt.NDArray[Any]:
        rs, cs = slices(w)
        block: npt.NDArray[Any] = lazy[:, rs, cs].compute(scheduler="threads", num_workers=workers)
        return block

    return write_cog_windows(
        read, geobox, out_path, bands=lazy.shape[0], dtype=str(lazy.dtype), nodata=nodata,
        kind=kind, mask_geom=mask_geom, valid_geom=valid_geom, window=window,
        descriptions=descriptions, progress=progress,
    )  # fmt: skip
