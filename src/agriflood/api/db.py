"""All SQL used by the API and the agent. Parameterised only; no string-built values."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

_COLUMNS = """
    r.event, r.method, r.shape_id, b.name, b.level, r.region_ha, r.observed_ha, r.flooded_ha,
    r.cropland_observed_ha, r.flooded_cropland_ha, r.pct_cropland_flooded, r.observed_frac
"""
_FROM = "FROM region_impact r JOIN admin_boundaries b USING (shape_id)"
# Sort keys are a fixed mapping: user input only ever selects a key, never becomes SQL.
ORDER = {
    "flooded_cropland_ha": "r.flooded_cropland_ha DESC",
    "pct_cropland_flooded": "r.pct_cropland_flooded DESC NULLS LAST",
    "flooded_ha": "r.flooded_ha DESC",
    "name": "b.name ASC",
}


def async_url(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql+asyncpg://")


def make_engine(url: str) -> AsyncEngine:
    return create_async_engine(async_url(url), pool_pre_ping=True)


async def _rows(engine: AsyncEngine, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        result = await conn.execute(text(sql), params)
        return [dict(r) for r in result.mappings()]


async def events(engine: AsyncEngine) -> list[dict[str, Any]]:
    return await _rows(
        engine,
        "SELECT event, method, count(*) AS regions FROM region_impact GROUP BY 1, 2 ORDER BY 1, 2",
        {},
    )


async def impact(
    engine: AsyncEngine, event: str, method: str, level: str, *, order: str = "flooded_cropland_ha",
    min_pct: float | None = None, name_like: str | None = None, district: str | None = None,
    limit: int = 50, offset: int = 0,
) -> list[dict[str, Any]]:  # fmt: skip
    where = ["r.event = :event", "r.method = :method", "b.level = :level"]
    params: dict[str, Any] = {
        "event": event, "method": method, "level": level, "limit": limit, "offset": offset,
    }  # fmt: skip
    if min_pct is not None:
        where.append("r.pct_cropland_flooded >= :min_pct")
        params["min_pct"] = min_pct
    if name_like is not None:
        where.append("b.name ILIKE :name")
        params["name"] = f"%{name_like}%"
    if district is not None:
        # sub-districts whose representative point lies inside the named district
        where.append(
            "EXISTS (SELECT 1 FROM admin_boundaries d WHERE d.level = 'ADM2' "
            "AND d.name ILIKE :district AND ST_Contains(d.geom, ST_PointOnSurface(b.geom)))"
        )
        params["district"] = district
    sql = (
        f"SELECT {_COLUMNS} {_FROM} WHERE {' AND '.join(where)} "
        f"ORDER BY {ORDER[order]}, b.shape_id LIMIT :limit OFFSET :offset"
    )
    return await _rows(engine, sql, params)


async def region(engine: AsyncEngine, shape_id: str) -> list[dict[str, Any]]:
    sql = f"SELECT {_COLUMNS} {_FROM} WHERE r.shape_id = :id ORDER BY r.event, r.method"
    return await _rows(engine, sql, {"id": shape_id})


async def totals(engine: AsyncEngine, event: str, method: str) -> dict[str, Any] | None:
    sql = f"""
        SELECT :event AS event, :method AS method, count(*) AS districts,
               sum(r.flooded_ha) AS flooded_ha,
               sum(r.flooded_cropland_ha) AS flooded_cropland_ha,
               sum(r.cropland_observed_ha) AS cropland_observed_ha,
               sum(r.observed_ha) / nullif(sum(r.region_ha), 0) AS observed_frac
        {_FROM} WHERE r.event = :event AND r.method = :method AND b.level = 'ADM2'
        HAVING count(*) > 0
    """
    rows = await _rows(engine, sql, {"event": event, "method": method})
    return rows[0] if rows else None


async def districts_geojson(engine: AsyncEngine, event: str, method: str) -> str:
    sql = f"""
        SELECT json_build_object('type', 'FeatureCollection', 'features', coalesce(json_agg(
            json_build_object('type', 'Feature',
                'geometry', ST_AsGeoJSON(ST_SimplifyPreserveTopology(b.geom, 0.002), 5)::json,
                'properties', json_build_object('shape_id', r.shape_id, 'name', b.name,
                    'flooded_ha', r.flooded_ha, 'flooded_cropland_ha', r.flooded_cropland_ha,
                    'pct_cropland_flooded', r.pct_cropland_flooded,
                    'observed_frac', r.observed_frac))), '[]'::json))::text AS fc
        {_FROM} WHERE r.event = :event AND r.method = :method AND b.level = 'ADM2'
    """
    return str((await _rows(engine, sql, {"event": event, "method": method}))[0]["fc"])


async def flood_geojson(
    engine: AsyncEngine, event: str, method: str, *, bbox: tuple[float, float, float, float] | None,
    limit: int, offset: int,
) -> str:  # fmt: skip
    where = ["event = :event", "method = :method"]
    params: dict[str, Any] = {"event": event, "method": method, "limit": limit, "offset": offset}
    if bbox is not None:
        # the GIST index on geom serves this filter
        where.append("ST_Intersects(geom, ST_MakeEnvelope(:w, :s, :e, :n, 4326))")
        params.update(zip("wsen", bbox, strict=True))
    sql = f"""
        SELECT json_build_object('type', 'FeatureCollection', 'features', coalesce(json_agg(
            json_build_object('type', 'Feature', 'geometry', ST_AsGeoJSON(geom, 5)::json,
                'properties', json_build_object('area_ha', area_ha))), '[]'::json))::text AS fc
        FROM (SELECT geom, area_ha FROM flood_polygons WHERE {" AND ".join(where)}
              ORDER BY area_ha DESC, id LIMIT :limit OFFSET :offset) p
    """
    return str((await _rows(engine, sql, params))[0]["fc"])


async def aoi_impact(
    engine: AsyncEngine, event: str, method: str, aoi_geojson: str
) -> dict[str, Any]:
    """Flood polygon area inside a user AOI. Areas on geography (metres), not degrees."""
    sql = """
        WITH aoi AS (SELECT ST_SetSRID(ST_GeomFromGeoJSON(:aoi), 4326) AS g)
        SELECT ST_Area(aoi.g::geography) / 10000 AS aoi_ha,
               coalesce(sum(ST_Area(ST_Intersection(p.geom, aoi.g)::geography)), 0) / 10000
                   AS flooded_ha,
               count(p.id) AS polygons
        FROM aoi LEFT JOIN flood_polygons p
            ON p.event = :event AND p.method = :method AND ST_Intersects(p.geom, aoi.g)
        GROUP BY aoi.g
    """
    params = {"event": event, "method": method, "aoi": aoi_geojson}
    return (await _rows(engine, sql, params))[0]


async def create_analysis(engine: AsyncEngine, job_id: str, request_json: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO analyses (id, status, request) "
                "VALUES (:id, 'queued', CAST(:req AS jsonb))"
            ),
            {"id": job_id, "req": request_json},
        )


async def set_analysis(
    engine: AsyncEngine, job_id: str, status: str, result: str | None = None,
    error: str | None = None,
) -> None:  # fmt: skip
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE analyses SET status = :status, result = CAST(:result AS jsonb), "
                "error = :error, finished_at = CASE WHEN :status IN ('done', 'failed') "
                "THEN now() END WHERE id = :id"
            ),
            {"id": job_id, "status": status, "result": result, "error": error},
        )


async def get_analysis(engine: AsyncEngine, job_id: str) -> dict[str, Any] | None:
    rows = await _rows(engine, "SELECT * FROM analyses WHERE id = :id", {"id": job_id})
    return rows[0] if rows else None
