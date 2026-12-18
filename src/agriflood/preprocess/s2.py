"""Sentinel-2 L2A preprocessing: reflectance, SCL cloud/shadow mask, spectral indices, previews.

Facts that bite (processing baseline >= 04.00, i.e. every 2022 scene): DN includes a +1000 offset,
so reflectance = (DN - 1000) / 10000. SCL is 20 m while the bands we use are 10 m.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
from scipy.ndimage import binary_dilation

FloatArr = npt.NDArray[np.floating[Any]]
BoolArr = npt.NDArray[np.bool_]

SCL_WATER = 6


def baseline_offset(baseline: str, boa_offset: int = -1000, since: str = "04.00") -> int:
    """DN offset to apply for a given processing baseline string such as '04.00' or '05.10'."""

    def ver(s: str) -> tuple[int, ...]:
        return tuple(int(p) for p in s.split("."))

    return boa_offset if ver(baseline) >= ver(since) else 0


def reflectance(
    dn: npt.NDArray[np.integer[Any]], offset: int = -1000, scale: float = 1e-4, nodata: int = 0
) -> FloatArr:
    """DN -> surface reflectance in [0, ...); nodata -> NaN; below-offset values clamp to 0."""
    refl = (dn.astype(np.float32) + np.float32(offset)) * np.float32(scale)
    refl = np.maximum(refl, np.float32(0.0))
    refl[dn == nodata] = np.nan
    return refl


def scl_to_10m(scl20: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Nearest-neighbour 2x upsample of the 20 m SCL (classes are categories: never interpolate)."""
    return np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)


def cloud_mask(
    scl: npt.NDArray[np.uint8], mask_classes: Iterable[int], dilate_px: int = 0
) -> BoolArr:
    """True where a pixel must be excluded. Water (class 6) is never a seed of the mask.

    Dilation grows the mask by ``dilate_px`` pixels (clouds are fuzzy at the edges and shadows
    are displaced from their clouds). Note the trade-off: SCL sometimes labels dark flood water as
    cloud shadow (class 3); that is why the class list is configurable.
    """
    classes = [c for c in mask_classes if c != SCL_WATER]
    mask = np.isin(scl, classes)
    if dilate_px > 0:
        mask = binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=dilate_px)
    return np.asarray(mask, dtype=bool)


def apply_mask(arr: FloatArr, mask: BoolArr) -> FloatArr:
    out = arr.copy()
    out[mask] = np.nan
    return out


def _norm_diff(a: FloatArr, b: FloatArr) -> FloatArr:
    """(a - b) / (a + b), NaN where the denominator is 0 or any input is NaN."""
    num, den = a - b, a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den != 0, num / den, np.nan)
    return np.asarray(out, dtype=np.float32)


def ndvi(nir: FloatArr, red: FloatArr) -> FloatArr:
    return _norm_diff(nir, red)


def ndwi(green: FloatArr, nir: FloatArr) -> FloatArr:
    """McFeeters NDWI: open water > 0."""
    return _norm_diff(green, nir)


def mndwi(green: FloatArr, swir1: FloatArr) -> FloatArr:
    """Modified NDWI (Xu 2006): suppresses built-up noise better than NDWI."""
    return _norm_diff(green, swir1)


def _stretch(band: FloatArr, lo: float, hi: float) -> npt.NDArray[np.uint8]:
    scaled = np.clip((np.nan_to_num(band, nan=lo) - lo) / (hi - lo), 0, 1)
    return np.asarray(scaled * 255, dtype=np.uint8)


def _percentiles(band: FloatArr, low: float = 2, high: float = 98) -> tuple[float, float]:
    valid = band[~np.isnan(band)]
    if valid.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(valid, [low, high])
    return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1.0)


def _decimate(arr: FloatArr, max_size: int) -> FloatArr:
    step = max(1, int(np.ceil(max(arr.shape) / max_size)))
    return arr[::step, ::step]


def false_colour_png(
    nir: FloatArr, red: FloatArr, green: FloatArr, path: Path, max_size: int = 1024
) -> Path:
    """Colour-infrared composite (R=NIR, G=Red, B=Green): vegetation red, water dark/blue-black."""
    bands = [_decimate(b, max_size) for b in (nir, red, green)]
    rgb = np.dstack([_stretch(b, *_percentiles(b)) for b in bands])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(path)
    return path


def s1_composite_png(vv_db: FloatArr, vh_db: FloatArr, path: Path, max_size: int = 1024) -> Path:
    """SAR composite with FIXED dB stretches so scenes are comparable: R=VV, G=VH, B=VV-VH."""
    vv, vh = _decimate(vv_db, max_size), _decimate(vh_db, max_size)
    rgb = np.dstack([_stretch(vv, -25, 0), _stretch(vh, -30, -5), _stretch(vv - vh, 0, 15)])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(path)
    return path
