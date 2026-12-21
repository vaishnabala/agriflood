"""Flood raster -> simplified polygons (WGS84), window by window."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import rasterio
from rasterio.features import shapes
from rasterio.windows import transform as window_transform
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from agriflood.preprocess.align import windows


def flood_polygons(
    path: Path, *, min_area_m2: float = 5000.0, simplify_m: float = 10.0, window: int = 2048
) -> Iterator[tuple[BaseGeometry, float]]:
    """(geometry in the raster CRS, area in m2) for flood patches of at least ``min_area_m2``.

    Patches crossing a window edge come out as two pieces (adequate for display and area)."""
    with rasterio.open(path) as ds:
        for w in windows(ds.height, ds.width, window):
            a = ds.read(1, window=w)
            flood = a == 1
            if not flood.any():
                continue
            for geom, _ in shapes(
                a, mask=flood, connectivity=8, transform=window_transform(w, ds.transform)
            ):
                poly = shape(geom)
                if poly.area >= min_area_m2:
                    yield poly.simplify(simplify_m, preserve_topology=True), poly.area
