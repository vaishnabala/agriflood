"""geoBoundaries (gbOpen, ODbL) boundaries: fetch, select districts, load to PostGIS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import requests
from shapely import MultiPolygon, Polygon
from sqlalchemy import Engine, text

from agriflood.core.config import BBox, Event
from agriflood.data.download import download_file, file_hash

API = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/{level}/"


def fetch_boundaries(
    iso: str, level: str, dest_dir: Path, *, simplified: bool = True
) -> tuple[Path, dict[str, Any]]:
    """Download the current gbOpen snapshot and return (path, provenance record)."""
    meta = requests.get(API.format(iso=iso, level=level), timeout=60).json()
    url = meta["simplifiedGeometryGeoJSON" if simplified else "gjDownloadURL"]
    path = download_file(
        url, dest_dir / f"{iso}-{level}{'_simplified' if simplified else ''}.geojson"
    )
    record = {
        "iso": iso,
        "level": level,
        "simplified": simplified,
        "url": url,
        "sha256": file_hash(path),
        "license": meta.get("boundaryLicense"),
        "year": meta.get("boundaryYearRepresented"),
        "unit_count_full": meta.get("admUnitCount"),
    }
    return path, record


def load_boundaries(path: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        raise ValueError(f"expected EPSG:4326 boundaries, got {gdf.crs}")
    return gdf


def select_districts(gdf: gpd.GeoDataFrame, names: tuple[str, ...] | list[str]) -> gpd.GeoDataFrame:
    """Exact-name selection; every name must match exactly one unit (fail loudly otherwise)."""
    parts = []
    for n in names:
        hit = gdf[gdf["shapeName"] == n]
        if len(hit) != 1:
            raise ValueError(f"district {n!r} matched {len(hit)} units (need exactly 1)")
        parts.append(hit)
    return gpd.GeoDataFrame(pd.concat(parts), crs=gdf.crs)


def derive_bbox(districts: gpd.GeoDataFrame, buffer_deg: float = 0.0) -> BBox:
    w, s, e, n = (float(v) for v in districts.total_bounds)
    return (w - buffer_deg, s - buffer_deg, e + buffer_deg, n + buffer_deg)


def event_aoi(event: Event, gdf: gpd.GeoDataFrame) -> tuple[BBox, gpd.GeoDataFrame | None]:
    """Event AOI bbox: explicit if given, else derived from named districts (+ buffer)."""
    if event.bbox is not None:
        return event.bbox, None
    sel = select_districts(gdf, event.districts)
    return derive_bbox(sel, event.aoi_buffer_deg), sel


def _as_multipolygon(geom: Polygon | MultiPolygon) -> MultiPolygon:
    return geom if isinstance(geom, MultiPolygon) else MultiPolygon([geom])


def upsert_boundaries(
    engine: Engine, gdf: gpd.GeoDataFrame, level: str, snapshot_url: str | None = None
) -> int:
    """Idempotent load into ``admin_boundaries`` (re-running updates rows, never duplicates)."""
    sql = text(
        """
        INSERT INTO admin_boundaries (shape_id, level, name, iso, snapshot_url, geom)
        VALUES (:shape_id, :level, :name, :iso, :url, ST_Multi(ST_GeomFromText(:wkt, 4326)))
        ON CONFLICT (shape_id) DO UPDATE SET
            level = EXCLUDED.level, name = EXCLUDED.name, iso = EXCLUDED.iso,
            snapshot_url = EXCLUDED.snapshot_url, geom = EXCLUDED.geom
        """
    )
    rows = [
        {
            "shape_id": r.shapeID,
            "level": level,
            "name": r.shapeName,
            "iso": r.shapeGroup,
            "url": snapshot_url,
            "wkt": _as_multipolygon(r.geometry).wkt,
        }
        for r in gdf.itertuples()
    ]
    with engine.begin() as conn:
        conn.execute(sql, rows)
    return len(rows)


def write_catalog(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
