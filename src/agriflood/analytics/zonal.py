"""Zonal flood statistics with exactextract (pixels weighted by the fraction inside a polygon)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import rasterio
from exactextract import exact_extract
from rasterio.enums import ColorInterp

Arr = npt.NDArray[Any]
CROPLAND = 40  # ESA WorldCover class
BANDS = ("observed", "flood", "cropland_observed", "flooded_cropland")


def indicator_bands(classes: Arr, worldcover: Arr) -> Arr:
    """Four 0/1 bands (see BANDS) from flood classes and WorldCover on the same grid."""
    observed = classes != 255
    flood = classes == 1
    crop = observed & (worldcover == CROPLAND)
    return np.stack([observed, flood, crop, flood & (worldcover == CROPLAND)]).astype(np.uint8)


def zonal_impact(indicator_path: Path, regions: gpd.GeoDataFrame) -> list[dict[str, Any]]:
    """Hectares per region. ``regions`` needs ``shape_id``, ``name``; any CRS (reprojected)."""
    with rasterio.open(indicator_path) as ds:
        crs = ds.crs
        pixel_ha = abs(ds.transform.a * ds.transform.e) / 10_000
        if ColorInterp.alpha in ds.colorinterp:
            raise ValueError("indicator raster has an alpha band: it would mask the other bands")
        if not crs.is_projected:
            raise ValueError("area needs a projected grid (degrees are not metres)")
    local = regions.to_crs(crs)
    stats = exact_extract(
        str(indicator_path), local, ["sum"], include_cols=["shape_id", "name"], output="pandas"
    )
    out: list[dict[str, Any]] = []
    for _, row in stats.iterrows():
        ha = {b: float(row[f"band_{i}_sum"]) * pixel_ha for i, b in enumerate(BANDS, start=1)}
        area = float(local.loc[local["shape_id"] == row["shape_id"]].geometry.area.sum()) / 10_000
        out.append(
            {
                "shape_id": row["shape_id"],
                "name": row["name"],
                "region_ha": round(area, 2),
                "observed_ha": round(ha["observed"], 2),
                "flooded_ha": round(ha["flood"], 2),
                "cropland_observed_ha": round(ha["cropland_observed"], 2),
                "flooded_cropland_ha": round(ha["flooded_cropland"], 2),
                "pct_cropland_flooded": round(
                    100 * ha["flooded_cropland"] / ha["cropland_observed"], 2
                )
                if ha["cropland_observed"] > 0
                else None,
                "observed_frac": round(ha["observed"] / area, 4) if area else 0.0,
            }
        )
    return out
