"""Layers on the common grid: S2 index composites, WorldCover, permanent water, DEM slope."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from agriflood.preprocess.s2 import cloud_mask, mndwi, ndvi, reflectance

Arr = npt.NDArray[Any]
INDEX_SCALE = 10000
INDEX_NODATA = -32768


def warped_reader(
    paths: Sequence[Path | str],
    geobox: GeoBox,
    *,
    resampling: Resampling,
    fill: float,
    dtype: str,
) -> Callable[[Window], Arr]:
    """``read(window)`` that warps one or more rasters onto ``geobox`` (later files fill gaps)."""

    def read(w: Window) -> Arr:
        out = np.full((1, int(w.height), int(w.width)), fill, dtype)
        for p in paths:
            with (
                rasterio.open(p) as src,
                WarpedVRT(
                    src, crs=str(geobox.crs), transform=geobox.affine, width=geobox.width,
                    height=geobox.height, resampling=resampling,
                ) as vrt,
            ):  # fmt: skip
                a = vrt.read(1, window=w, masked=True)
            empty = np.isnan(out[0]) if np.isnan(fill) else out[0] == fill  # NaN != NaN
            take = empty & ~np.ma.getmaskarray(a)
            out[0][take] = a.data[take]
        return out

    return read


def permanent_water(occurrence: Arr, threshold_pct: int, nodata: int = 255) -> Arr:
    """JRC occurrence (0-100 %) -> 1 permanent water, 0 not; nodata stays nodata."""
    out = (occurrence >= threshold_pct).astype(np.uint8)
    out[occurrence == nodata] = 0
    return out


def slope_degrees(dem: Arr, res_m: float) -> Arr:
    """Slope from central differences (Horn-like, degrees). NaN DEM cells give NaN."""
    dy, dx = np.gradient(dem.astype(np.float32), res_m)
    return np.asarray(np.degrees(np.arctan(np.hypot(dx, dy))), dtype=np.float32)


def index_composite(
    stack: dict[str, Arr],
    *,
    offsets: Sequence[int],
    scl_classes: Sequence[int],
    dilate_px: int,
) -> Arr:
    """Per-pixel median NDVI and MNDWI over dates -> int16 (2, h, w), nodata where never clear.

    ``stack`` holds (time, h, w) DN arrays B03, B04, B08, B11 and SCL on one 20 m grid.
    """
    n = stack["SCL"].shape[0]
    idx = np.full((2, n, *stack["SCL"].shape[1:]), np.nan, np.float32)
    for t in range(n):
        bad = cloud_mask(stack["SCL"][t], scl_classes, dilate_px) | (stack["B04"][t] == 0)
        r = {b: reflectance(stack[b][t], offsets[t]) for b in ("B03", "B04", "B08", "B11")}
        for k, v in enumerate((ndvi(r["B08"], r["B04"]), mndwi(r["B03"], r["B11"]))):
            v[bad] = np.nan
            idx[k, t] = v
    clear = np.isfinite(idx).any(axis=1)
    med = np.zeros(clear.shape, np.float32)
    for k in range(2):
        if clear[k].any():
            med[k][clear[k]] = np.nanmedian(idx[k][:, clear[k]], axis=0)
    out = np.full(clear.shape, INDEX_NODATA, np.int16)
    out[clear] = np.round(med[clear] * INDEX_SCALE).astype(np.int16)
    return out


def chip_windows(valid: Arr, size: int, min_valid_frac: float) -> list[dict[str, float | int]]:
    """Non-overlapping ``size`` chips (full ones only) with enough valid pixels."""
    out: list[dict[str, float | int]] = []
    for r in range(0, valid.shape[0] - size + 1, size):
        for c in range(0, valid.shape[1] - size + 1, size):
            frac = float(valid[r : r + size, c : c + size].mean())
            if frac >= min_valid_frac:
                out.append({"row": r, "col": c, "valid_frac": round(frac, 4)})
    return out
