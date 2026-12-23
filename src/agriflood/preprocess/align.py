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

import json
import shutil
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

from agriflood.core.scratch import scratch_dir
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
    checkpoint_every: int = 4,
) -> Path:
    """Fill a COG on ``geobox`` window by window from ``read(window) -> (bands, h, w)``.

    Peak memory is about one window. Pixels outside ``mask_geom`` (grid CRS) become ``nodata``.
    Windows that do not touch ``valid_geom`` (where data can exist at all, e.g. a scene
    footprint) are written as nodata WITHOUT calling ``read``.

    Resumable: the partly written file and the list of finished windows live in a work folder
    named after ``out_path`` (in the scratch dir). A restart with the same grid and window size
    skips finished windows; it is deleted after the COG is complete. Progress is saved every
    ``checkpoint_every`` computed windows (the file is closed and reopened so it is on disk).
    """
    work = scratch_dir() / "resume" / f"{out_path.parent.name}__{out_path.name}.work"
    tmp, state = work / "aligned.tif", work / "done.json"
    signature = [geobox.height, geobox.width, window, bands, dtype, str(geobox.affine)]
    done: set[int] = set()
    resumed = False
    if state.exists() and tmp.exists():
        saved = json.loads(state.read_text("utf-8"))
        if saved["signature"] == signature:
            done, resumed = set(saved["done"]), True
    if not resumed:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        with rasterio.open(
            tmp, "w", driver="GTiff", width=geobox.width, height=geobox.height, count=bands,
            dtype=dtype, crs=str(geobox.crs), transform=geobox.affine, nodata=nodata,
            tiled=True, blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER",
            # data bands, never RGB(A): a 4-band uint8 file would otherwise mask on band 4
            photometric="MINISBLACK",
        ) as new:  # fmt: skip
            if descriptions:
                for i, d in enumerate(descriptions, start=1):
                    new.set_band_description(i, d)

    def save(n_done: set[int]) -> None:
        tmp_state = state.with_suffix(".tmp")
        tmp_state.write_text(json.dumps({"signature": signature, "done": sorted(n_done)}), "utf-8")
        tmp_state.replace(state)

    all_windows = list(windows(geobox.height, geobox.width, window))
    computed, since_checkpoint = 0, 0
    dst = rasterio.open(tmp, "r+")
    try:
        for n, w in enumerate(all_windows):
            if progress is not None:
                progress(n + 1, len(all_windows), computed)
            if n in done:
                continue
            box_w = box(*window_bounds(w, geobox.affine))
            skip = any(g is not None and not g.intersects(box_w) for g in (valid_geom, mask_geom))
            if skip:
                dst.write(np.full((bands, int(w.height), int(w.width)), nodata, dtype), window=w)
            else:
                computed += 1
                block = read(w)
                if mask_geom is not None:
                    inside = geometry_mask(
                        [mask_geom], out_shape=block.shape[1:],
                        transform=window_transform(w, geobox.affine), invert=True,
                    )  # fmt: skip
                    block[:, ~inside] = nodata
                dst.write(block, window=w)
            done.add(n)
            since_checkpoint += 0 if skip else 1
            if since_checkpoint >= checkpoint_every:
                dst.close()
                save(done)
                dst = rasterio.open(tmp, "r+")
                since_checkpoint = 0
    finally:
        dst.close()
    out = translate_to_cog(tmp, out_path, kind=kind, nodata=nodata)
    shutil.rmtree(work, ignore_errors=True)
    return out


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
