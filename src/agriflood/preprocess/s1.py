"""Sentinel-1 RTC preprocessing: linear <-> dB, VV/VH ratio, Lee speckle filter, scene grouping.

RTC (radiometric terrain correction) data on Planetary Computer is gamma0 *linear power*.
Order matters: speckle filtering happens in the LINEAR domain (speckle is multiplicative and the
Lee model assumes intensity), then convert to dB.
Stored unfiltered; the filter is applied at use time.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import dask.array as da
import numpy as np
import numpy.typing as npt
from scipy.ndimage import uniform_filter
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

Array = npt.NDArray[np.floating[Any]]


def linear_to_db(x: Array, min_linear: float = 1e-6) -> Array:
    """10*log10(x); values <= min_linear are clamped (avoids -inf); NaN stays NaN."""
    return np.asarray(
        10.0 * np.log10(np.maximum(x, min_linear)), dtype=np.float32
    )  # NaN propagates


def db_to_linear(db: Array) -> Array:
    return np.asarray(np.power(10.0, db / 10.0), dtype=np.float32)


def vv_vh_ratio_db(vv_db: Array, vh_db: Array) -> Array:
    """VV/VH ratio in dB: log of a ratio is a difference, so no second log is needed."""
    return np.asarray(vv_db - vh_db, dtype=np.float32)


def db_to_int16(db: Array, scale: float = 0.01, nodata: int = -32768) -> npt.NDArray[np.int16]:
    """Quantise dB to int16 (0.01 dB steps by default); NaN -> nodata. Range +-327 dB is ample."""
    q = np.round(db / scale)
    out = np.where(np.isnan(db), nodata, np.clip(q, nodata + 1, 32767))
    return out.astype(np.int16)


def int16_to_db(q: npt.NDArray[np.int16], scale: float = 0.01, nodata: int = -32768) -> Array:
    out = q.astype(np.float32) * np.float32(scale)
    out[q == nodata] = np.nan
    return out


def _nan_mean(x: Array, size: int) -> tuple[Array, Array]:
    """Local mean ignoring NaNs, plus the local valid fraction."""
    valid = ~np.isnan(x)
    filled = np.where(valid, x, 0.0).astype(np.float64)
    frac = uniform_filter(valid.astype(np.float64), size, mode="reflect")
    total = uniform_filter(filled, size, mode="reflect")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(frac > 0, total / frac, np.nan)
    return mean, frac


def lee_filter(x: Array, size: int = 5, enl: float = 4.4) -> Array:
    """Lee (1980) speckle filter on LINEAR intensity.

    out = mean + w * (x - mean), w = (1 - cu^2/ci^2) / (1 + cu^2), clipped to [0, 1], where
    cu = 1/sqrt(ENL) is the speckle coefficient of variation and ci the local one. In homogeneous
    areas ci ~ cu so w -> 0 (output = local mean); at edges ci >> cu so w -> 1 (pixel preserved).
    NaN pixels are ignored in the window statistics and stay NaN in the output.
    """
    x64 = x.astype(np.float64)
    mean, _ = _nan_mean(x64, size)
    mean_sq, _ = _nan_mean(x64 * x64, size)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    cu2 = 1.0 / enl
    with np.errstate(invalid="ignore", divide="ignore"):
        ci2 = np.where(mean > 0, var / (mean * mean), np.inf)
        w = np.where(ci2 > 0, (1.0 - cu2 / ci2) / (1.0 + cu2), 0.0)
    w = np.clip(np.nan_to_num(w, nan=0.0), 0.0, 1.0)
    out = mean + w * (x64 - mean)
    out[np.isnan(x64)] = np.nan
    return out.astype(np.float32)


def lee_filter_dask(x: da.Array, size: int = 5, enl: float = 4.4) -> da.Array:
    """Chunk-safe Lee filter: each chunk is read with a ``size//2`` halo, so there are no seams."""
    depth = size // 2
    out: da.Array = x.map_overlap(  # type: ignore[no-untyped-call]
        lee_filter, depth=depth, boundary="reflect", dtype=np.float32, size=size, enl=enl
    )
    return out


def footprint_coverage(footprints: Iterable[BaseGeometry], region: BaseGeometry) -> float:
    """Share of ``region``'s area covered by the union of ``footprints`` (same CRS, projected)."""
    feet = list(footprints)
    if not feet or region.area == 0:
        return 0.0
    covered: float = unary_union(feet).intersection(region).area
    return covered / float(region.area)


Group = tuple[str, int, str]


def pair_pre_flood(pre: Iterable[Group], flood: Iterable[Group]) -> list[tuple[Group, Group]]:
    """Pre/flood group pairs that share relative orbit AND orbit state (same viewing geometry).

    Different orbits see the ground at different incidence angles, so backscatter differs even
    without a flood; only same-orbit pairs are valid for change detection. Ordered by orbit.
    """
    flood_by = {(o, st): g for g in sorted(flood) for (_, o, st) in [g]}
    pairs = [(p, flood_by[(p[1], p[2])]) for p in sorted(pre) if (p[1], p[2]) in flood_by]
    return sorted(pairs, key=lambda t: (t[0][1], t[0][2]))


def group_scenes(records: Iterable[dict[str, Any]]) -> dict[tuple[str, int, str], list[str]]:
    """Group catalog items by (UTC date, relative orbit, orbit state).

    Scenes of one group are consecutive frames of the same pass and are mosaicked together.
    Pre/post-flood comparisons must use the SAME (orbit, state): viewing geometry changes the
    backscatter, so cross-orbit differences are not flood signal.
    """
    groups: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for r in records:
        key = (str(r["datetime"])[:10], int(r["sat:relative_orbit"]), str(r["sat:orbit_state"]))
        groups[key].append(str(r["id"]))
    return {k: sorted(v) for k, v in sorted(groups.items())}


# --- aligned loading (odc-stac) ------------------------------------------------------------------

RTC_NODATA = -32768.0


def s1_block_to_int16(
    lin: npt.NDArray[np.floating[Any]],
    *,
    min_linear: float = 1e-6,
    scale: float = 0.01,
    nodata_in: float = RTC_NODATA,
    nodata_out: int = -32768,
) -> npt.NDArray[np.int16]:
    """One block of RTC linear gamma0 -> int16 dB. Invalid = NaN, the -32768 fill value that
    odc-stac leaves outside a scene footprint, or non-positive power (not physical)."""
    invalid = np.isnan(lin) | (lin == nodata_in) | (lin <= 0)
    db = linear_to_db(np.where(invalid, np.float32(np.nan), lin), min_linear)
    return db_to_int16(db, scale, nodata_out)


def load_s1_group(items: list[Any], geobox: Any, *, chunk: int = 512) -> da.Array:
    """Lazy (2, y, x) float32 linear VV/VH for ONE group (same date + orbit) on ``geobox``.

    Bilinear resampling is right for continuous backscatter. ``groupby='solar_day'`` merges
    the consecutive frames of one pass; more than one day in a group means a grouping bug.
    """
    import odc.stac

    ds = odc.stac.load(
        items,
        bands=["vv", "vh"],
        geobox=geobox,
        chunks={"x": chunk, "y": chunk},
        groupby="solar_day",
        resampling="bilinear",
    )
    if ds.sizes["time"] != 1:
        raise ValueError(f"expected one solar day per S1 group, got {ds.sizes['time']}")
    arr: da.Array = ds.to_dataarray("band").isel(time=0).data
    return arr


def s1_int16_lazy(
    lin: da.Array, *, min_linear: float = 1e-6, scale: float = 0.01, nodata_out: int = -32768
) -> da.Array:
    out: da.Array = lin.map_blocks(
        s1_block_to_int16,
        dtype=np.int16,
        min_linear=min_linear,
        scale=scale,
        nodata_out=nodata_out,
    )
    return out
